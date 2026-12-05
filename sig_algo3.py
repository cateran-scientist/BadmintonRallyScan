# -*- coding: utf-8 -*-
"""回合检测算法 v3：击球密度 + 迟滞分段 + 边界吸附

与 v2 的区别：不再用大 gap 把击球链硬连起来（会把两个回合并成一段），
改为在"有效击球密度"曲线上做迟滞分段，再用真实击球点吸附边界。
"""
import argparse
import csv
import itertools

import numpy as np

MANUAL = r'P:\tracknet\sig\manual.csv'
HITS = r'P:\tracknet\sig\audio_hits.csv'
ACT = r'P:\tracknet\out10m\activity.csv'
FPS = 10.0


def smooth(x, k=5):
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k // 2), mode='edge'), ker, mode='valid')[:len(x)]


class Signals:
    def __init__(self):
        self.manual = [(float(r['start_s']), float(r['end_s'])) for r in
                       csv.DictReader(open(MANUAL, encoding='utf-8-sig'))]
        self.hits = np.array([(float(r['t']), float(r['strength'])) for r in
                              csv.DictReader(open(HITS))])
        rows = list(csv.DictReader(open(ACT)))
        self.mt = np.array([float(r['t_rel']) for r in rows])
        self.ma = smooth(np.array([float(r['act']) for r in rows]))
        self.dur = 600.0

    def motion(self, a, b):
        m = (self.mt >= a) & (self.mt <= b)
        return float(self.ma[m].mean()) if m.any() else 0.0


def valid_hits(S, hit_gate):
    return np.array([(t, s) for t, s in S.hits
                     if S.motion(t - 0.8, t + 0.8) >= hit_gate])


def density_curve(vh, n, win=1.5):
    """每 0.1s 的有效击球密度（次/秒）"""
    t = np.arange(n) / FPS
    ht = vh[:, 0] if len(vh) else np.zeros(0)
    d = np.zeros(n)
    for i, x in enumerate(t):
        d[i] = np.sum(np.abs(ht - x) <= win) / (2 * win)
    return t, d


def segment_hysteresis(t, d, enter, stay, min_len, merge_gap, bridge_motion=None):
    segs = []
    inside = False
    t0 = 0.0
    last = 0.0
    for i, v in enumerate(d):
        x = t[i]
        if not inside:
            if v >= enter:
                inside = True
                t0 = x
                last = x
        else:
            if v >= stay:
                last = x
            elif x - last >= min_len:
                inside = False
                segs.append([t0, last])
    if inside:
        segs.append([t0, last])

    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(s)
    return merged


def snap(vh, segs, pre=0.4, post=1.0, search=2.5):
    """把分段边界吸附到附近的真实击球点"""
    ht = vh[:, 0] if len(vh) else np.zeros(0)
    out = []
    for a, b in segs:
        near_a = ht[(ht >= a - search) & (ht <= a + search)]
        near_b = ht[(ht >= b - search) & (ht <= b + search)]
        s = (near_a.min() if len(near_a) else a) - pre
        e = (near_b.max() if len(near_b) else b) + post
        out.append([max(0.0, s), min(600.0, e)])
    return out


def detect(S, hit_gate=0.034, win=1.5, enter=0.8, stay=0.4, min_len=0.8,
           merge_gap=1.0, pre=0.4, post=1.0):
    vh = valid_hits(S, hit_gate)
    n = int(S.dur * FPS)
    t, d = density_curve(vh, n, win)
    segs = segment_hysteresis(t, d, enter, stay, min_len, merge_gap)
    segs = snap(vh, segs, pre, post)
    # 至少 1.5s
    return [s for s in segs if s[1] - s[0] >= 1.5], vh


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def evaluate(S, segs, verbose=True):
    manual = S.manual
    used = set()
    rows = []
    for s, e in manual:
        best, bi = 0.0, -1
        for i, (ps, pe) in enumerate(segs):
            ov = overlap(s, e, ps, pe)
            if ov > best:
                best, bi = ov, i
        hit = best >= max(0.6, 0.45 * (e - s))
        if hit:
            used.add(bi)
            ps, pe = segs[bi]
            rows.append((s, e, ps, pe, best, hit, ps - s, pe - e))
        else:
            rows.append((s, e, np.nan, np.nan, best, False, np.nan, np.nan))
    fp = [i for i in range(len(segs)) if i not in used]

    def bucket(dd):
        return 'long(>=8s)' if dd >= 8 else ('mid(4-8s)' if dd >= 4 else 'short(<4s)')

    stats = {}
    for r in rows:
        b = bucket(r[1] - r[0])
        st = stats.setdefault(b, [0, 0, [], [], 0])
        st[0] += 1
        if r[5]:
            st[1] += 1
            st[2].append(r[6])
            st[3].append(r[7])
            if abs(r[6]) <= 1.5 and abs(r[7]) <= 2.0:
                st[4] += 1

    if verbose:
        print('\n 人工区间 -> 检测区间')
        for s, e, ps, pe, ov, hit, ds, de in rows:
            if hit:
                print(' OK   %6.2f-%6.2f (%5.2fs) -> %6.2f-%6.2f  ov=%4.2f ds=%+5.2f de=%+5.2f' %
                      (s, e, e - s, ps, pe, ov, ds, de))
            else:
                print(' MISS %6.2f-%6.2f (%5.2fs)  ov=%.2f' % (s, e, e - s, ov))
        if fp:
            print(' 未匹配检测段:')
            for i in fp:
                print('   FP %6.2f-%6.2f (%5.2fs)' % (segs[i][0], segs[i][1],
                                                      segs[i][1] - segs[i][0]))
        print('\n 检测率 / 边界:')
        for b in ('long(>=8s)', 'mid(4-8s)', 'short(<4s)'):
            if b in stats:
                tot, ok, ds, de, clean = stats[b]
                print('  %-11s %2d/%2d=%.2f  |ds|均=%.2fs |de|均=%.2fs  边界合格 %d/%d' % (
                    b, ok, tot, ok / tot,
                    np.mean(np.abs(ds)) if ds else np.nan,
                    np.mean(np.abs(de)) if de else np.nan, clean, ok))
        okall = sum(v[1] for v in stats.values())
        print('  合计 %d/%d=%.2f；检测段 %d 个（未匹配 %d 个，共 %.0fs）' %
              (okall, len(manual), okall / len(manual), len(segs), len(fp),
               sum(segs[i][1] - segs[i][0] for i in fp)))
    return dict(rows=rows, fp=fp, stats=stats, segs=segs)


def score_of(st, S):
    stats = st['stats']
    lo_t, lo_o, ds, de, clean = stats.get('long(>=8s)', [0, 0, [], [], 0])
    all_ok = sum(v[1] for v in stats.values())
    fp_dur = sum(st['segs'][i][1] - st['segs'][i][0] for i in st['fp'])
    # 长回合：检测率 + 边界合格 都算分
    return (60 * lo_o / max(1, lo_t) + 40 * clean / max(1, lo_t)
            + 25 * all_ok / len(S.manual) - fp_dur / 40)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', action='store_true')
    for name, dflt, typ in (('hit_gate', 0.034, float), ('win', 1.5, float),
                            ('enter', 0.8, float), ('stay', 0.4, float),
                            ('min_len', 0.8, float), ('merge_gap', 1.0, float)):
        ap.add_argument('--' + name, type=typ, default=dflt)
    a = ap.parse_args()
    S = Signals()
    segs, vh = detect(S, a.hit_gate, a.win, a.enter, a.stay, a.min_len, a.merge_gap)
    print('== v3 参数 hit_gate=%.3f win=%.1f enter=%.2f stay=%.2f min_len=%.1f merge=%.1f ==' %
          (a.hit_gate, a.win, a.enter, a.stay, a.min_len, a.merge_gap))
    print('有效击球 %d / %d' % (len(vh), len(S.hits)))
    evaluate(S, segs)
    if a.grid:
        res = []
        for hg, win, en, st_, ml, mg in itertools.product(
                [0.030, 0.034, 0.038], [1.2, 1.5, 2.0], [0.6, 0.8, 1.0],
                [0.3, 0.4, 0.55], [0.6, 0.9, 1.2], [0.8, 1.5, 2.5]):
            sg, _ = detect(S, hg, win, en, st_, ml, mg)
            ev = evaluate(S, sg, verbose=False)
            res.append((score_of(ev, S), hg, win, en, st_, ml, mg,
                        ev['stats'].get('long(>=8s)', [0, 0, [], [], 0])[:2],
                        ev['stats'].get('long(>=8s)', [0, 0, [], [], 0])[4],
                        sum(v[1] for v in ev['stats'].values()), len(ev['fp'])))
        res.sort(reverse=True)
        print('\n== v3 网格前 12 ==')
        for r in res[:12]:
            print(' score=%5.1f long=%d/%d clean=%d all=%d fp=%d | hg=%.3f win=%.1f '
                  'enter=%.2f stay=%.2f ml=%.1f mg=%.1f' %
                  (r[0], r[7][1], r[7][0], r[8], r[9], r[10], r[1], r[2], r[3], r[4], r[5], r[6]))
