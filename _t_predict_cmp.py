# -*- coding: utf-8 -*-
"""三种轨迹预测，谁更准？（用真人标出来的脚点序列当基准）

候选：hold（保持原位）／tri（最近 3 点线性外推）／kf（常速度，用最近两点估速）
指标：预测位置与真实位置的误差（米），按「断了几帧」分开统计。
注意：这里用的是「检测框算出来的脚点」，本身带噪声（截断框会偏 2~4 m），
所以结果只能比「谁更抗噪」，不能当成绝对精度。
"""
import json, statistics
import numpy as np

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
H = json.load(open('_t_hi.json', encoding='utf-8'))
Hg = np.array(H['Hg'], float)
SC = H.get('SC', [1.0, 1.0])
rows = D['people']['ylp640_256']
names = GT['names']
nF = min(len(rows), len(GT['frames']))
key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]


def foot(p):
    """脚点：躯干 x（肩 5/6 与髋 11/12 的中点），框底 y。像素坐标（640×360 归一）。"""
    b = p['bbox']
    k = p.get('kpts') or []
    xs = []
    for i in (5, 6, 11, 12):
        if i < len(k) and k[i][2] > 0.4:
            xs.append(k[i][0])
    x = (sum(xs) / len(xs)) if xs else (b[0] + b[2]) / 2
    return [x * 640, b[3] * 360]


def to_ground(px):
    v = np.array([px[0], px[1], 1.0])
    q = Hg @ v
    if abs(q[2]) < 1e-9:
        return None
    g = q[:2] / q[2]
    g = g * np.array(SC, float)
    if not np.all(np.isfinite(g)) or abs(g[0]) > 40 or abs(g[1]) > 60:
        return None
    return g


# 建「每个人每一帧的脚点」（取分数最高那个框）
seq = {}
for f in range(nF):
    best = {}
    for p in rows[f][1]:
        w = gts[f].get(key(p['bbox']))
        if w is None or w < 0:
            continue
        sc = p.get('score') or 0
        if w not in best or sc > best[w][0]:
            best[w] = (sc, p)
    for w, (sc, p) in best.items():
        g = to_ground(foot(p))
        if g is None:
            continue
        seq.setdefault(w, {})[f] = g

def predict(hist, gap, mode):
    """hist = [(帧, x, y), ...] 按帧递增，最后一帧是 h[-1]；预测 h[-1].f + gap 的位置。"""
    if not hist:
        return None
    fx, fy = hist[-1][1], hist[-1][2]
    if mode == 'hold' or len(hist) < 2:
        return np.array([fx, fy])
    if mode == 'tri':
        k = min(3, len(hist))
        ts = np.array([h[0] for h in hist[-k:]], float)
        xs = np.array([h[1] for h in hist[-k:]], float)
        ys = np.array([h[2] for h in hist[-k:]], float)
        if ts[-1] - ts[0] <= 0:
            return np.array([fx, fy])
        vx = (xs[-1] - xs[0]) / (ts[-1] - ts[0])
        vy = (ys[-1] - ys[0]) / (ts[-1] - ts[0])
        return np.array([fx + vx * gap, fy + vy * gap])
    if mode == 'kf':
        # 常速度，但速度只取最近一步，并做 0.5 收缩（抑制噪声）
        if len(hist) < 2:
            return np.array([fx, fy])
        dt = hist[-1][0] - hist[-2][0]
        if dt <= 0:
            return np.array([fx, fy])
        vx = (hist[-1][1] - hist[-2][1]) / dt
        vy = (hist[-1][2] - hist[-2][2]) / dt
        return np.array([fx + 0.5 * vx * gap, fy + 0.5 * vy * gap])
    return None


errs = {m: {} for m in ('hold', 'tri', 'kf')}
for w, fr in seq.items():
    fs = sorted(fr)
    for i in range(1, len(fs)):
        f0 = fs[i - 1]
        hist = [(g, fr[g][0], fr[g][1]) for g in fs[max(0, i - 3):i]]
        for gap in range(1, 9):
            f1 = f0 + gap
            if f1 not in fr:
                continue
            # 只有当这段真的是「断了几帧」才有意义：上一个观测到 f0，下一个是 f1
            if i < len(fs) and fs[i] != f1:
                continue
            truth = fr[f1]
            for m in errs:
                pr = predict(hist, gap, m)
                if pr is None:
                    continue
                e = float(np.hypot(pr[0] - truth[0], pr[1] - truth[1]))
                errs[m].setdefault(gap, []).append(e)

print('预测误差（米）· 按断帧数分档；括号里是该档样本数\n')
print('断帧   hold            tri             kf')
for gap in range(1, 9):
    line = ' %d  ' % gap
    for m in ('hold', 'tri', 'kf'):
        v = errs[m].get(gap, [])
        line += ('%6.3f (%4d)  ' % (statistics.median(v), len(v))) if v else '     —        '
    print(line)

print('\n汇总（1~8 帧全算）：')
for m in ('hold', 'tri', 'kf'):
    v = [e for g in errs[m] for e in errs[m][g]]
    if v:
        print('  %-5s 中位 %.3f m  平均 %.3f m  P90 %.3f m  样本 %d'
              % (m, statistics.median(v), sum(v) / len(v),
                 sorted(v)[int(0.9 * len(v))], len(v)))
