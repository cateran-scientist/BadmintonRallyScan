# -*- coding: utf-8 -*-
"""击球/回合评估台（任务书 Step 0）

读 app_state.json 的人标（hits / manual+backup）与机标（auto / auto_hits），输出：
* 击球级：检测率（±0.30/0.35/0.50）、可信度、时间偏差中位数
* 回合级：命中 / 被合并（一个大段吃掉两个回合）/ 漏检 / 误检
* 间隔合规：回合内间隔是否落在 0.5-2.2s，有没有 <0.45s 的双击

用法：
    python eval_hits.py                  # 评估 state 里现成的 auto / auto_hits
    python eval_hits.py --reseg 2.2      # 用固定阈值重切 auto_hits 再评
    python eval_hits.py --reseg dp       # 用 hit_gap.decode 重切
    python eval_hits.py --grid           # 阈值扫描
"""
import argparse
import json
import sys

import numpy as np

import hit_gap

PRE, POST = 0.25, 0.90
MIN_HITS, MIN_SPAN, MERGE_GAP = 2, 0.6, 1.0


def tv(x):
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict):
        return float(x.get('t', x.get('time', 0)))
    return float(x[0])


def load(path='app_state.json'):
    cur = json.load(open(path, encoding='utf-8'))
    kbak = 'app_state.backup.json'
    try:
        bak = json.load(open(kbak, encoding='utf-8'))
    except Exception:
        bak = {}
    k = [x for x in cur if x.lower().endswith('annot.mp4')][0]
    H = np.array(sorted(tv(h) for h in cur[k]['hits']))
    R = [tuple(map(float, r[:2])) for r in cur[k].get('manual') or []]
    kb = [x for x in bak if x.lower().endswith('annot.mp4')]
    if kb:
        R += [tuple(map(float, r[:2])) for r in bak[kb[0]].get('manual') or []]
    R = sorted(R)
    merged = []
    for a, b in R:
        if merged and a <= merged[-1][1] - 0.3 * min(b - a, merged[-1][1] - merged[-1][0]):
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    A = np.array(sorted(tv(h) for h in cur[k].get('auto_hits') or []))
    G = [(g['start'], g['end']) for g in cur[k].get('auto') or []]
    return H, merged, A, G


def seg_from_hits(times, method='dp', gap=2.2, detect_rate=0.51, tau=0.35):
    t = np.asarray(sorted(times), float)
    if method == 'dp':
        segs = hit_gap.decode(t, detect_rate=detect_rate, tau=tau)
        return [(float(t[s[0]]), float(t[s[-1]]), len(s)) for s in segs]
    chains = hit_gap.split_chains(t, gap)
    return [(c[0], c[-1], len(c)) for c in chains if len(c) >= MIN_HITS]


def overlap(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def eval_hits(H, A):
    out = {}
    for tol in (0.30, 0.35, 0.50):
        d = np.array([np.min(np.abs(A - h)) for h in H]) if len(A) else np.full(len(H), 9.)
        out['detect_rate@%.2f' % tol] = float((d <= tol).mean())
    if len(A):
        inside = np.array([any(a - 1e-6 <= x <= b + 1e-6 for a, b in H and [(0, 0)]) for x in []])
    return out


def pr(H, A, R, tol):
    rec = float(np.mean([np.min(np.abs(A - h)) <= tol for h in H])) if len(A) else 0.0
    d = np.array([np.min(np.abs(H - a)) for a in A]) if len(A) else np.zeros(0)
    inR = np.array([any(a0 <= a <= b0 for a0, b0 in R) for a in A]) if len(A) else np.zeros(0, bool)
    prec = float((d[inR] <= tol).mean()) if inR.any() else 0.0
    return rec, prec, int(inR.sum()), int(((d[inR] > tol)).sum())


def eval_rally(R, G, min_ov=0.45):
    hit = merged = miss = 0
    for r in R:
        ov = [overlap(r[0], r[1], g[0], g[1]) for g in G]
        k = int(np.argmax(ov)) if ov else -1
        if k < 0 or ov[k] < min_ov:
            miss += 1
            continue
        # 这个机标段是否同时覆盖了别的回合
        others = sum(1 for r2 in R if r2 is not r and overlap(r2[0], r2[1], G[k][0], G[k][1]) >= min_ov)
        if others:
            merged += 1
        else:
            hit += 1
    false = 0
    for g in G:
        if max([overlap(r[0], r[1], g[0], g[1]) for r in R] or [0]) < min_ov:
            false += 1
    return hit, merged, miss, false


def gap_compliance(times, segs):
    t = np.asarray(times, float)
    inside = []
    for s in segs:
        inside.extend(np.diff(t[s[0]:s[1] + 1] if isinstance(s, tuple) else t[s]).tolist())
    inside = np.array(inside)
    if not len(inside):
        return dict(n=0, bad=0, double=0)
    ok = ((inside >= 0.45) & (inside <= 2.2)).mean()
    return dict(n=int(len(inside)), ok=float(ok), double=int((inside < 0.45).sum()))


def report(H, R, A, G, name):
    print('=' * 62)
    print('%s  机标拍 %d / 回合 %d' % (name, len(A), len(G)))
    for tol in (0.30, 0.35, 0.50):
        rec, prec, nin, nbad = pr(H, A, R, tol)
        print('  击球 ±%.2fs  检测率 %.1f%%  区间内可信度 %.1f%% (%d/%d)'
              % (tol, 100 * rec, 100 * prec, nin - nbad, nin))
    if len(A):
        d = np.array([np.min(np.abs(A - h)) for h in H])
        off = np.array([A[int(np.argmin(np.abs(A - h)))] - h for h in H])
        print('  时间偏差中位 %+.2fs   未命中 %d/%d' % (np.median(off), int((d > 0.35).sum()), len(H)))
    h, m, ms, f = eval_rally(R, G)
    print('  回合  命中 %d / 被合并 %d / 漏 %d / 误检 %d   (共 %d 人工回合 → %d 机标段)'
          % (h, m, ms, f, len(R), len(G)))
    print('  检测率 %.0f%%  可信度 %.0f%%  F1 %.2f'
          % (100 * h / max(1, len(R)), 100 * h / max(1, h + m + f),
             2 * h / max(1, 2 * h + m + ms + f)))
    return h, m, ms, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reseg', default=None, help='用 auto_hits 重切：2.2 / 3.0 / dp')
    ap.add_argument('--grid', action='store_true')
    ap.add_argument('--grid2', action='store_true', help='DP 的 detect_rate × tau 扫描')
    ap.add_argument('--detect-rate', type=float, default=0.51)
    ap.add_argument('--tau', type=float, default=0.35)
    a = ap.parse_args()
    H, R, A, G = load()
    print('人工：%d 拍 / %d 回合；机标：%d 拍 / %d 段' % (len(H), len(R), len(A), len(G)))
    report(H, R, A, G, '现成 state（v7）')
    if a.grid:
        print('\n--- 固定阈值扫描（在现有 auto_hits 上重切）---')
        best = None
        for g in np.arange(1.6, 5.01, 0.1):
            segs = seg_from_hits(A, 'thr', g)
            h, m, ms, f = eval_rally(R, segs)
            f1 = 2 * h / max(1, 2 * h + m + ms + f)
            if best is None or f1 > best[0]:
                best = (f1, g, h, m, ms, f)
            if abs(g * 10 % 2) < 1e-6:
                print('  GAP=%.1f  %d 段  命中 %d 合并 %d 漏 %d 误 %d  F1=%.2f'
                      % (g, len(segs), h, m, ms, f, f1))
        print('  最优 GAP=%.1f  F1=%.2f (命中 %d/合并 %d/漏 %d/误 %d)'
              % (best[1], best[0], best[2], best[3], best[4], best[5]))
    if a.grid2:
        print('\n--- DP(hazard) 扫描：detect_rate × tau → 回合 F1 ---')
        rows = []
        for r in (0.45, 0.51, 0.60, 0.70, 0.80, 0.90):
            for tau in (0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70):
                segs = seg_from_hits(A, 'dp', detect_rate=r, tau=tau)
                h, m, ms, f = eval_rally(R, segs)
                f1 = 2 * h / max(1, 2 * h + m + ms + f)
                rows.append((f1, r, tau, len(segs), h, m, ms, f))
        rows.sort(reverse=True)
        for f1, r, tau, ns, h, m, ms, f in rows[:10]:
            print('  F1=%.3f  detect_rate=%.2f tau=%.2f  段=%d  命中 %d 合并 %d 漏 %d 误 %d'
                  % (f1, r, tau, ns, h, m, ms, f))
    if a.reseg:
        if a.reseg == 'dp':
            segs = seg_from_hits(A, 'dp', detect_rate=a.detect_rate, tau=a.tau)
            name = 'DP(hazard) r=%.2f τ=%.2f 重切' % (a.detect_rate, a.tau)
        else:
            segs = seg_from_hits(A, 'thr', float(a.reseg))
            name = 'GAP=%s 重切' % a.reseg
        report(H, R, A, segs, name)
        gi = gap_compliance(A, segs)
        print('  回合内间隔 %d 个，合规 %.0f%%，<0.45s 双击 %d'
              % (gi['n'], 100 * gi.get('ok', 0), gi['double']))


if __name__ == '__main__':
    main()
