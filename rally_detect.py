# -*- coding: utf-8 -*-
"""回合检测 v4（最终算法）

思路
----
1. 音频击球候选（100 Hz，4 频段自适应抬升）——"击球声"信号
2. 每个击球点用球场运动量做门控（±0.8s），剔除邻场击球声
3. 有效击球按 4.2s 内间隔连成链（长回合内部最大击球间隔实测 3.8s）
4. 链内"低运动长间隔"切断（防止邻场零散击球把两个回合并起来）
5. 链级验收：拍数、时长、平均运动量
6. 边界回推：起点=首个击球-0.4s，终点=末个击球+1.0s（人工标注的平均偏差）

长回合优先：验收门槛按拍数/时长双条件，短回合宁可漏。
"""
import argparse
import csv
import json
import os

import numpy as np

MANUAL = r'P:\tracknet\sig\manual.csv'
HITS = r'P:\tracknet\sig\audio_hits.csv'
MOTION = r'P:\tracknet\sig\motion2.csv'


def smooth(x, k=5):
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k // 2), mode='edge'), ker, mode='valid')[:len(x)]


class Signals:
    def __init__(self):
        self.manual = [(float(r['start_s']), float(r['end_s'])) for r in
                       csv.DictReader(open(MANUAL, encoding='utf-8-sig'))]
        self.hits = np.array([(float(r['t']), float(r['strength'])) for r in
                              csv.DictReader(open(HITS))])
        rows = list(csv.DictReader(open(MOTION)))
        self.mt = np.array([float(r['t']) for r in rows])
        self.mc = smooth(np.array([float(r['court']) for r in rows]))
        self.dur = 600.0

    def motion(self, a, b):
        m = (self.mt >= a) & (self.mt <= b)
        return float(self.mc[m].mean()) if m.any() else 0.0


def detect(S, hit_gate=0.034, chain_gap=4.2, split_gap=2.2, split_motion=0.040,
           min_hits=3, min_span=2.0, seg_motion=0.040, pre=0.4, post=1.0):
    hits = [(t, s, S.motion(t - 0.8, t + 0.8)) for t, s in S.hits]
    valid = [h for h in hits if h[2] >= hit_gate]

    chains, cur = [], []
    for h in valid:
        if cur and h[0] - cur[-1][0] > chain_gap:
            chains.append(cur)
            cur = []
        cur.append(h)
    if cur:
        chains.append(cur)

    pieces = []
    for c in chains:
        cur = [c[0]]
        for h in c[1:]:
            gap = h[0] - cur[-1][0]
            if gap > split_gap and S.motion(cur[-1][0] + 0.3, h[0] - 0.3) < split_motion:
                pieces.append(cur)
                cur = [h]
            else:
                cur.append(h)
        pieces.append(cur)

    segs = []
    for p in pieces:
        t0, t1 = p[0][0], p[-1][0]
        if len(p) < min_hits or t1 - t0 < min_span:
            continue
        mot = S.motion(t0, t1)
        if mot < seg_motion:
            continue
        conf = min(1.0, mot / 0.075) * 0.6 + min(1.0, len(p) / 10) * 0.4
        segs.append(dict(start=max(0.0, t0 - pre), end=min(S.dur, t1 + post),
                         hits=len(p), motion=round(mot, 4), conf=round(conf, 3)))
    segs.sort(key=lambda x: x['start'])
    out = []
    for s in segs:
        if out and s['start'] <= out[-1]['end']:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
            out[-1]['motion'] = max(out[-1]['motion'], s['motion'])
        else:
            out.append(s)
    return out


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def evaluate(S, segs, verbose=True):
    manual = S.manual
    rows = []
    for s, e in manual:
        ovs = [overlap(s, e, g['start'], g['end']) for g in segs]
        best = max(ovs) if ovs else 0.0
        bi = int(np.argmax(ovs)) if ovs else -1
        cover = sum(o for o in ovs) / max(1e-6, e - s)
        ok = best >= max(0.6, 0.35 * (e - s)) or cover >= 0.6
        rows.append((s, e, best, cover, ok, bi))
    used = set()
    for r in rows:
        if r[4]:
            for i, g in enumerate(segs):
                if overlap(r[0], r[1], g['start'], g['end']) > 0.2:
                    used.add(i)
    fp = [i for i in range(len(segs)) if i not in used]

    def bucket(x):
        return 'long(>=8s)' if x >= 8 else ('mid(4-8s)' if x >= 4 else 'short(<4s)')

    stats = {}
    for s, e, best, cover, ok, bi in rows:
        st = stats.setdefault(bucket(e - s), [0, 0, [], [], 0])
        st[0] += 1
        if ok:
            st[1] += 1
            g = segs[bi]
            st[2].append(g['start'] - s)
            st[3].append(g['end'] - e)
            if abs(g['start'] - s) <= 1.5 and abs(g['end'] - e) <= 2.0:
                st[4] += 1
    if verbose:
        print('\n 人工区间 -> 检测结果')
        for s, e, best, cover, ok, bi in rows:
            if ok:
                g = segs[bi]
                print(' OK   %6.2f-%6.2f (%5.2fs) -> %6.2f-%6.2f  ov=%4.2f cov=%.2f ds=%+5.2f de=%+5.2f' %
                      (s, e, e - s, g['start'], g['end'], best, cover,
                       g['start'] - s, g['end'] - e))
            else:
                print(' MISS %6.2f-%6.2f (%5.2fs)  ov=%.2f cov=%.2f' % (s, e, e - s, best, cover))
        if fp:
            print(' 未匹配检测段:')
            for i in fp:
                g = segs[i]
                print('   FP %6.2f-%6.2f (%5.2fs) hits=%d mot=%.4f conf=%.2f' %
                      (g['start'], g['end'], g['end'] - g['start'], g['hits'],
                       g['motion'], g['conf']))
        print('\n 检测率 / 边界:')
        for b in ('long(>=8s)', 'mid(4-8s)', 'short(<4s)'):
            if b in stats:
                tot, ok, ds, de, clean = stats[b]
                print('  %-11s %2d/%2d=%.2f  |ds|均=%.2fs |de|均=%.2fs  边界合格(±1.5/±2.0) %d/%d' % (
                    b, ok, tot, ok / tot,
                    np.mean(np.abs(ds)) if ds else np.nan,
                    np.mean(np.abs(de)) if de else np.nan, clean, ok))
        okall = sum(v[1] for v in stats.values())
        print('  合计 %d/%d=%.2f；检测段 %d 个（未匹配 %d 个，共 %.0fs）' %
              (okall, len(manual), okall / len(manual), len(segs), len(fp),
               sum(segs[i]['end'] - segs[i]['start'] for i in fp)))
    return dict(rows=rows, fp=fp, stats=stats)


def score_of(st, S):
    stats = st['stats']
    lo_t, lo_o, ds, de, clean = stats.get('long(>=8s)', [0, 0, [], [], 0])
    all_ok = sum(v[1] for v in stats.values())
    fp_dur = sum(st['segs'][i]['end'] - st['segs'][i]['start'] for i in st['fp']) \
        if 'segs' in st else 0
    return (60 * lo_o / max(1, lo_t) + 40 * clean / max(1, lo_t)
            + 25 * all_ok / len(S.manual) - fp_dur / 50)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--json_out', default=r'P:\tracknet\sig\segments.json')
    for n, d in (('hit_gate', 0.034), ('chain_gap', 4.2), ('split_gap', 2.2),
                 ('split_motion', 0.040), ('seg_motion', 0.040)):
        ap.add_argument('--' + n, type=float, default=d)
    ap.add_argument('--min_hits', type=int, default=3)
    ap.add_argument('--min_span', type=float, default=2.0)
    a = ap.parse_args()
    S = Signals()
    segs = detect(S, a.hit_gate, a.chain_gap, a.split_gap, a.split_motion,
                  a.min_hits, a.min_span, a.seg_motion)
    print('== v4 hit_gate=%.3f chain_gap=%.1f split=%.1fs/%.3f min_hits=%d min_span=%.1f seg_mot=%.3f ==' %
          (a.hit_gate, a.chain_gap, a.split_gap, a.split_motion, a.min_hits, a.min_span, a.seg_motion))
    st = evaluate(S, segs)
    with open(a.json_out, 'w', encoding='utf-8') as f:
        json.dump(segs, f, ensure_ascii=False, indent=1)
    print('segments ->', a.json_out)

    if a.grid:
        import itertools
        res = []
        for hg, cg, sg, sm_, mh, ms in itertools.product(
                [0.030, 0.034, 0.038], [3.6, 4.2, 5.0], [2.0, 2.5],
                [0.036, 0.042], [3, 4], [2.0, 3.0]):
            sg_segs = detect(S, hg, cg, sg, sm_, mh, ms, 0.040)
            ev = evaluate(S, sg_segs, verbose=False)
            ev['segs'] = sg_segs
            res.append((score_of(ev, S), hg, cg, sg, sm_, mh, ms,
                        ev['stats'].get('long(>=8s)', [0, 0, [], [], 0])[:2],
                        ev['stats'].get('long(>=8s)', [0, 0, [], [], 0])[4],
                        sum(v[1] for v in ev['stats'].values()), len(ev['fp'])))
        res.sort(reverse=True)
        print('\n== v4 网格前 12 ==')
        for r in res[:12]:
            print(' score=%5.1f long=%d/%d clean=%d all=%d fp=%d | hg=%.3f cg=%.1f split=%.1f/%.3f mh=%d ms=%.1f' %
                  (r[0], r[7][1], r[7][0], r[8], r[9], r[10],
                   r[1], r[2], r[3], r[4], r[5], r[6]))
