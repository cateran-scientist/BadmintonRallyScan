# -*- coding: utf-8 -*-
"""对比两种回合起点信号：视频 onset vs 击球画发球峰。

做法：用 app_state 里的机标击球 + 已持久化的近场运动量，离线重跑
rally_stream._segment 的切分逻辑（近似复刻），再分别用两种信号修正起点、
补漏回合，最后和人标 manual 段对比。只做实验，不改服务端。
"""
import json
import os

import numpy as np

import hit_gap

ROOT = os.path.dirname(os.path.abspath(__file__))
GAP = hit_gap.cut_point(detect_rate=0.78)
PRE, POST = 0.25, 0.90
MIN_HITS, MIN_SPAN, MERGE_GAP = 2, 0.6, 0.4
EDGE_SPAN, EDGE_PEAK = 1.6, 0.010
STRENGTH, NEAR_PEAK = 1.40, 0.020
PEAK_BIAS = 0.10
VALLEY_LOW, VALLEY_RUN, VALLEY_HITS, VALLEY_MIN_SEG = 0.020, 2.0, 1, 10.0


def load():
    st = json.load(open(os.path.join(ROOT, 'app_state.json'), encoding='utf-8'))
    e = st[r'p:\tracknet\annot.mp4']
    man = sorted((float(a), float(b)) for a, b, *_ in e['manual'])
    auto = sorted((float(g['start']), float(g['end'])) for g in e['auto'])
    hits = sorted((float(t), float(s)) for t, s in e['auto_hits'])
    sig = json.load(open(os.path.join(ROOT, 'sig', 'signal_f1cccc0ae621e979.json'),
                         encoding='utf-8'))
    mt = np.array([x[0] for x in sig['motion']], float)
    mn = np.array([x[1] for x in sig['motion']], float)
    vj = json.load(open(os.path.join(ROOT, 'sig', 'vhit_f1cccc0ae621e979.json'),
                        encoding='utf-8'))
    serve = sorted(float(t) for t, v, s in vj['events'] if s)
    peaks = sorted(float(t) for t, v, s in vj['events'])
    score = np.array(vj['score'], float)
    return man, auto, hits, mt, mn, serve, peaks, score


def near_peak(mt, mn, t):
    i0 = int(np.searchsorted(mt, t - 0.15))
    i1 = int(np.searchsorted(mt, t + 0.85, side='right'))
    return float(mn[i0:i1].max()) if i1 > i0 else 0.0


def build_segments(hits, mt, mn, t_end=600.0):
    core = [(t, s) for t, s in hits
            if s >= STRENGTH and near_peak(mt, mn, t) >= NEAR_PEAK]
    valid = core
    chains, cur = [], []
    for h in core:
        if cur and h[0] - cur[-1][0] > GAP:
            chains.append(cur)
            cur = []
        cur.append(h)
    if cur:
        chains.append(cur)
    times = [t for t, _ in hits]
    segs = []
    for c in chains:
        if len(c) < MIN_HITS:
            continue
        a, b = c[0][0], c[-1][0]
        i = times.index(a)
        while i - 1 >= 0:
            t = times[i - 1]
            if a - t > EDGE_SPAN or near_peak(mt, mn, t) < EDGE_PEAK:
                break
            a = t
            i -= 1
        j = times.index(b)
        while j + 1 < len(times):
            t = times[j + 1]
            if t - b > EDGE_SPAN or near_peak(mt, mn, t) < EDGE_PEAK:
                break
            b = t
            j += 1
        if b - a < MIN_SPAN:
            continue
        segs.append(dict(start=max(0.0, a - PRE), end=min(t_end, b + POST),
                         hits=len(c), last=b))
    out = []
    for s in sorted(segs, key=lambda x: x['start']):
        if out and s['start'] - out[-1]['end'] <= MERGE_GAP:
            out[-1]['end'] = max(out[-1]['end'], s['end'])
            out[-1]['hits'] += s['hits']
            out[-1]['last'] = max(out[-1]['last'], s['last'])
        else:
            out.append(s)
    # 段内长静默切分
    final = []
    for g in out:
        a, b = g['start'], g['end']
        if b - a < VALLEY_MIN_SEG:
            final.append(g)
            continue
        i0 = int(np.searchsorted(mt, a + 0.4))
        i1 = int(np.searchsorted(mt, b - 0.4))
        ts, vs = mt[i0:i1], mn[i0:i1]
        best, s0 = None, None
        for k in range(len(vs)):
            if vs[k] < VALLEY_LOW:
                if s0 is None:
                    s0 = k
                if ts[k] - ts[s0] >= VALLEY_RUN:
                    if best is None or (ts[k] - ts[s0]) > (ts[best[1]] - ts[best[0]]):
                        best = (s0, k)
            else:
                s0 = None
        if best is not None:
            t0, t1 = float(ts[best[0]]), float(ts[best[1]])
            nh = sum(1 for t in [x[0] for x in valid] if t0 <= t <= t1)
            cut = (t0 + t1) / 2
            if nh <= VALLEY_HITS and cut - a >= 1.2 and b - cut >= 1.2:
                final.append(dict(start=round(a, 2), end=round(cut, 2),
                                  hits=g['hits'], last=g['last']))
                final.append(dict(start=round(cut, 2), end=round(b, 2),
                                  hits=g['hits'], last=g['last']))
                continue
        final.append(g)
    return final, valid


def onsets(score):
    T, V = score[:, 0], score[:, 1]
    out = []
    for i in range(len(T)):
        t = T[i]
        b0, b1 = np.searchsorted(T, t - 3.5), np.searchsorted(T, t - 0.6)
        if b1 - b0 < 10:
            continue
        base = V[b0:b1].mean()
        p0, p1 = np.searchsorted(T, t), np.searchsorted(T, t + 0.6)
        post = V[p0:p1].max() if p1 > p0 else 0.0
        if base < 0.02 and post > 0.15 and post > base * 2:
            if not out or t - out[-1] >= 2.0:
                out.append(t)
            elif post > V[np.searchsorted(T, out[-1])]:
                out[-1] = t
    return out


def correct(segs, points, shift, add, core, peaks, t_end=600.0):
    out = [dict(g) for g in segs]
    out.sort(key=lambda x: x['start'])
    ht = [t for t, _ in core]

    def evid(p, before=1.5, after=1.5):
        return (any(p - before <= t <= p + after for t in ht)
                or any(p - before <= t <= p + after for t in peaks))

    # 修正晚起点：只看上一段结束之后、本段起点之前的信号，且信号附近有击球/画面峰
    for k, g in enumerate(out):
        lo = max(g['start'] - 3.5, out[k - 1]['end'] + 0.4 if k else 0.0)
        cand = [p for p in points if lo <= p <= g['start'] - 0.4 and evid(p)]
        if cand:
            ns = max(cand) - shift
            if ns < g['end'] - 1.2:
                g['start'] = max(0.0, ns)
    # 补漏：信号落在所有段之外、附近有击球/画面峰，按同一链重建起止
    if add:
        for p in points:
            if any(g['start'] - 0.5 <= p <= g['end'] + 0.5 for g in out):
                continue
            if not evid(p):
                continue
            hs = [t for t in ht if p - 1.5 <= t <= p + 10.0]
            chain = []
            if hs:
                chain = [hs[0]]
                for t in hs[1:]:
                    if t - chain[-1] <= GAP:
                        chain.append(t)
                    else:
                        break
            pk = [t for t in peaks if p - 1.0 <= t <= p + 10.0]
            if not chain and len(pk) < 2:
                continue
            last = max(chain) if chain else pk[-1]
            end = min(t_end, last + POST)
            s = max(0.0, p - shift)
            if chain:
                s = max(0.0, min(s, chain[0] - PRE))
            if end - s < MIN_SPAN:
                continue
            if any(not (end <= g['start'] or s >= g['end']) for g in out):
                continue
            out.append(dict(start=s, end=end, hits=len(chain), last=last))
        out.sort(key=lambda x: x['start'])
    return out


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def evaluate(segs, man):
    used_m, used_s = set(), set()
    for i, (S, E) in enumerate(man):
        best = None
        for j, g in enumerate(segs):
            inter = overlap(S, E, g['start'], g['end'])
            union = (E - S) + (g['end'] - g['start']) - inter
            iou = inter / union if union > 0 else 0
            if iou >= 0.5:
                if best is None or iou > best[0]:
                    best = (iou, j)
        if best and best[1] not in used_s:
            used_m.add(i)
            used_s.add(best[1])
    tp = len(used_m)
    prec = tp / max(1, len(segs))
    rec = tp / max(1, len(man))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    errs = []
    for i in used_m:
        S, E = man[i]
        cand = [g for g in segs
                if overlap(S, E, g['start'], g['end'])
                / max(1e-9, (E - S) + (g['end'] - g['start'])) >= 0.25]
        if cand:
            errs.append(min(cand, key=lambda g: abs(g['start'] - S))['start'] - S)
    return tp, len(segs) - tp, prec, rec, f1, (np.median(np.abs(errs)) if errs else 0)


def main():
    man, auto, hits, mt, mn, serve, peaks, score = load()
    base, valid = build_segments(hits, mt, mn)
    print('人标 %d 段；当前机标 %d 段' % (len(man), len(auto)))
    print('离线复刻基线 %d 段' % len(base))
    for tag, segs in (('当前 auto', [dict(start=a, end=b) for a, b in auto]),
                      ('离线基线', base)):
        tp, fp, p, r, f1, err = evaluate(segs, man)
        print('%-10s TP %2d FP %2d | 可信 %3.0f%% 检测 %3.0f%% F1 %.2f 起点误差中位 %.2fs'
              % (tag, tp, fp, 100 * p, 100 * r, f1, err))
    on = onsets(score)
    print('\n信号点：onset %d 个，发球峰 %d 个' % (len(on), len(serve)))
    print('\n%-30s %4s %4s %6s %6s %5s %7s' % ('方案', 'TP', 'FP', '可信', '检测', 'F1', '起点误差'))
    best = []
    for name, pts in (('onset', on), ('发球峰', serve)):
        for sh in (0.25, 0.5, 0.75, 1.0, 1.25):
            for add in (False, True):
                segs = correct(base, pts, sh, add, valid, peaks)
                tp, fp, p, r, f1, err = evaluate(segs, man)
                tag = '%s shift=%.2f%s' % (name, sh, ' +补漏' if add else '')
                print('%-30s %4d %4d %5.0f%% %5.0f%% %5.2f %6.2fs'
                      % (tag, tp, fp, 100 * p, 100 * r, f1, err))
                best.append((f1, tag))
    best.sort(reverse=True)
    print('\nF1 最好：')
    for f1, tag in best[:5]:
        print('  %.2f  %s' % (f1, tag))


if __name__ == '__main__':
    main()
