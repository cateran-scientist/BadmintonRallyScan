# -*- coding: utf-8 -*-
"""回合检测算法 v2 + 评估（长回合优先）

管线：
  1. 音频击球候选（100 Hz）逐点运动量门控（剔除别处球场的击球声）
  2. 有效击球按时间间距聚成链
  3. 链级验收：拍数、时长、平均运动量
  4. 边界回推：起点=首个击球-0.3s，终点=末个击球+1.0s
  5. 近邻合并
"""
import argparse
import csv
import itertools

import numpy as np

MANUAL = r'P:\tracknet\sig\manual.csv'
HITS = r'P:\tracknet\sig\audio_hits.csv'
ACT = r'P:\tracknet\out10m\activity.csv'


def load_manual():
    return [(float(r['start_s']), float(r['end_s'])) for r in
            csv.DictReader(open(MANUAL, encoding='utf-8-sig'))]


def load_hits():
    return np.array([(float(r['t']), float(r['strength'])) for r in
                     csv.DictReader(open(HITS))])


def smooth(x, k=5):
    ker = np.ones(k) / k
    return np.convolve(np.pad(x, (k // 2, k // 2), mode='edge'), ker, mode='valid')[:len(x)]


class Signals:
    def __init__(self):
        self.manual = load_manual()
        self.hits = load_hits()
        rows = list(csv.DictReader(open(ACT)))
        self.mt = np.array([float(r['t_rel']) for r in rows])
        self.ma = smooth(np.array([float(r['act']) for r in rows]))
        self.dur = 600.0
        self.cache = {}

    def motion(self, a, b):
        key = (round(a, 2), round(b, 2))
        if key in self.cache:
            return self.cache[key]
        m = (self.mt >= a) & (self.mt <= b)
        v = float(self.ma[m].mean()) if m.any() else 0.0
        self.cache[key] = v
        return v


def detect(S, gap=3.4, hit_gate=0.038, min_hits=3, min_span=1.8,
           seg_mgate=0.042, pre=0.3, post=1.0, merge_gap=2.0):
    valid = [(t, s) for t, s in S.hits if S.motion(t - 0.8, t + 0.8) >= hit_gate]
    chains, cur = [], []
    for t, s in valid:
        if cur and t - cur[-1][0] > gap:
            chains.append(cur)
            cur = []
        cur.append((t, s))
    if cur:
        chains.append(cur)

    segs = []
    for c in chains:
        t0, t1 = c[0][0], c[-1][0]
        if len(c) < min_hits or t1 - t0 < min_span:
            continue
        if S.motion(t0, t1) < seg_mgate:
            continue
        segs.append([max(0.0, t0 - pre), min(S.dur, t1 + post), len(c)])

    segs.sort()
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = max(merged[-1][1], s[1])
            merged[-1][2] += s[2]
        else:
            merged.append(s)
    return [tuple(x) for x in merged]


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def evaluate(S, segs, verbose=True, quiet=False):
    manual = S.manual
    matched = set()
    rows = []
    for s, e in manual:
        best, bi = 0.0, -1
        for i, (ps, pe, n) in enumerate(segs):
            ov = overlap(s, e, ps, pe)
            if ov > best:
                best, bi = ov, i
        hit = best >= max(0.6, 0.45 * (e - s))
        if hit:
            matched.add(bi)
        rows.append((s, e, segs[bi][0] if hit else np.nan,
                     segs[bi][1] if hit else np.nan, best, hit, bi))
    fp = [i for i in range(len(segs)) if i not in matched]

    def bucket(d):
        return 'long(>=8s)' if d >= 8 else ('mid(4-8s)' if d >= 4 else 'short(<4s)')

    stats = {}
    for r in rows:
        b = bucket(r[1] - r[0])
        st = stats.setdefault(b, [0, 0, [], []])
        st[0] += 1
        if r[5]:
            st[1] += 1
            st[2].append(r[2] - r[0])
            st[3].append(r[3] - r[1])

    if verbose and not quiet:
        print('\n 人工区间 -> 检测区间')
        for s, e, ps, pe, ov, hit, bi in rows:
            if hit:
                print(' OK   %6.2f-%6.2f (%5.2fs) -> %6.2f-%6.2f  ov=%4.2f ds=%+5.2f de=%+5.2f' %
                      (s, e, e - s, ps, pe, ov, ps - s, pe - e))
            else:
                print(' MISS %6.2f-%6.2f (%5.2fs)  ov=%.2f' % (s, e, e - s, ov))
        if fp:
            print(' 未匹配检测段:')
            for i in fp:
                ps, pe, n = segs[i][:3]
                print('   FP %6.2f-%6.2f (%5.2fs) hits=%d' % (ps, pe, pe - ps, n))

    def f1_of(sub):
        tot = ok = 0
        for b, (t_, o_, ds_, de_) in stats.items():
            if b in sub:
                tot += t_
                ok += o_
        return ok, tot

    if not quiet:
        print('\n 检测率（按人工回合时长分桶）:')
        for b in ('long(>=8s)', 'mid(4-8s)', 'short(<4s)'):
            if b in stats:
                tot, ok, ds, de = stats[b]
                print('  %-11s %2d/%2d = %.2f   |ds|均=%.2fs  |de|均=%.2fs' % (
                    b, ok, tot, ok / tot,
                    np.mean(np.abs(ds)) if ds else np.nan,
                    np.mean(np.abs(de)) if de else np.nan))
        okall = sum(v[1] for v in stats.values())
        print('  合计 %d/%d=%.2f；检测段 %d 个（未匹配 %d 个）' %
              (okall, len(manual), okall / len(manual), len(segs), len(fp)))
    return dict(rows=rows, fp=fp, stats=stats, segs=segs)


def score_of(st, S):
    stats = st['stats']
    lo_t, lo_o = stats.get('long(>=8s)', [0, 0])[:2]
    all_ok = sum(v[1] for v in stats.values())
    fp_dur = sum(st['segs'][i][1] - st['segs'][i][0] for i in st['fp'])
    return (100 * lo_o / max(1, lo_t) + 40 * all_ok / len(S.manual)
            - fp_dur / 25)


def grid(S):
    res = []
    for gap, hg, mh, ms, sg in itertools.product(
            [2.5, 3.4, 4.2], [0.034, 0.038, 0.042],
            [2, 3, 4], [1.5, 2.5], [0.036, 0.042, 0.048]):
        segs = detect(S, gap=gap, hit_gate=hg, min_hits=mh,
                      min_span=ms, seg_mgate=sg)
        st = evaluate(S, segs, quiet=True)
        res.append((score_of(st, S), gap, hg, mh, ms, sg,
                    st['stats'].get('long(>=8s)', [0, 0])[:2],
                    sum(v[1] for v in st['stats'].values()), len(st['fp'])))
    res.sort(reverse=True)
    print('\n== 网格搜索前 15 ==')
    for r in res[:15]:
        print(' score=%6.1f long=%d/%d all=%d fp=%d | gap=%.1f hit_gate=%.3f '
              'min_hits=%d min_span=%.1f seg_gate=%.3f' %
              (r[0], r[6][1], r[6][0], r[7], r[8], r[1], r[2], r[3], r[4], r[5]))
    # 前后半段分别评估最优参数
    best = res[0]
    segs = detect(S, gap=best[1], hit_gate=best[2], min_hits=best[3],
                  min_span=best[4], seg_mgate=best[5])
    print('\n== 最优参数下的分半检查 ==')
    for name, lo, hi in (('前半 0-300s', 0, 300), ('后半 300-600s', 300, 600)):
        sub_manual = [x for x in S.manual if lo <= x[0] < hi]
        ok = 0
        for s, e in sub_manual:
            if any(overlap(s, e, ps, pe) >= max(0.6, 0.45 * (e - s)) for ps, pe, _ in segs):
                ok += 1
        long_sub = [(s, e) for s, e in sub_manual if e - s >= 8]
        long_ok = sum(1 for s, e in long_sub
                      if any(overlap(s, e, ps, pe) >= 0.45 * (e - s) for ps, pe, _ in segs))
        print('  %s: 合计 %d/%d, 长回合 %d/%d' % (name, ok, len(sub_manual), long_ok, len(long_sub)))
    return best


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--gap', type=float, default=3.4)
    ap.add_argument('--hit_gate', type=float, default=0.038)
    ap.add_argument('--min_hits', type=int, default=3)
    ap.add_argument('--min_span', type=float, default=1.8)
    ap.add_argument('--seg_mgate', type=float, default=0.042)
    ap.add_argument('--merge_gap', type=float, default=2.0)
    ap.add_argument('--pre', type=float, default=0.3)
    ap.add_argument('--post', type=float, default=1.0)
    a = ap.parse_args()
    S = Signals()
    segs = detect(S, gap=a.gap, hit_gate=a.hit_gate, min_hits=a.min_hits,
                  min_span=a.min_span, seg_mgate=a.seg_mgate,
                  pre=a.pre, post=a.post, merge_gap=a.merge_gap)
    print('== v2 参数 gap=%.1f hit_gate=%.3f min_hits=%d min_span=%.1f seg_gate=%.3f ==' %
          (a.gap, a.hit_gate, a.min_hits, a.min_span, a.seg_mgate))
    evaluate(S, segs)
    if a.grid:
        grid(S)
