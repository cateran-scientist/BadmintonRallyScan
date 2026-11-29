# -*- coding: utf-8 -*-
"""验证「间隔越大越可能是回合边界」——相邻两拍之间是否夹着人工回合的起/止。

判据：pair (t1,t2) 之间有边界 <=> 存在人工回合的 end 或 start 落在 (t1,t2) 内。
输出 in / be 两组间隔，以及后验 P(break|Δ) 单调曲线。
"""
import json
import numpy as np

def tv(x):
    return float(x) if isinstance(x, (int, float)) else float(x.get('t', x.get('time', 0)))

cur = json.load(open('app_state.json', encoding='utf-8'))
bak = json.load(open('app_state.backup.json', encoding='utf-8'))
kc = [k for k in cur if k.lower().endswith('annot.mp4')][0]
kb = [k for k in bak if k.lower().endswith('annot.mp4')][0]
H = np.array(sorted(tv(h) for h in cur[kc]['hits']))
R = sorted([tuple(map(float, r[:2])) for r in bak[kb]['manual']]
           + [tuple(map(float, r[:2])) for r in cur[kc]['manual']])
merged = []
for a, b in R:
    if merged and a <= merged[-1][1] - 0.3 * min(b - a, merged[-1][1] - merged[-1][0]):
        merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    else:
        merged.append((a, b))
R = merged
BND = np.array([x for a, b in R for x in (a, b)])
print('hits %d  rallies %d  boundaries %d' % (len(H), len(R), len(BND)))

def same_rally(t1, t2, pad=0.25):
    return any(a - pad <= t1 and t2 <= b + pad for a, b in R)

gaps, kinds = [], []
for i in range(len(H) - 1):
    t1, t2 = H[i], H[i + 1]
    g = t2 - t1
    nb = int(((BND > t1 + 1e-6) & (BND < t2 - 1e-6)).sum())
    gaps.append(g)
    # 优先：两拍都在同一个回合区间内 → 回合内；否则看中间有没有边界；都没有 → 未定
    kinds.append('in' if same_rally(t1, t2) else ('be' if nb else '?'))
gaps = np.array(gaps)
kinds = np.array(kinds)
inn = gaps[kinds == 'in']
bet = gaps[kinds == 'be']
unk = np.sort(gaps[kinds == '?'])
print('回合内 %d 个  中位 %.2f  p95 %.2f  范围 %.2f-%.2f'
      % (len(inn), np.median(inn), np.percentile(inn, 95), inn.min(), inn.max()))
print('回合间 %d 个  中位 %.2f  范围 %.2f-%.2f' % (len(bet), np.median(bet), bet.min(), bet.max()))
if len(unk):
    print('未定   %d 个  %s' % (len(unk), np.round(unk, 2)))
print('间隔 1.8-3.2 之间有几个：', int(((gaps > 1.8) & (gaps < 3.2)).sum()))

print('\n--- 分档 ---')
edges = [0, .6, .8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.8, 3.5, 5, 9, 1e9]
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = kinds[(gaps >= lo) & (gaps < hi)]
    if not len(sel):
        continue
    nb = (sel == 'be').sum()
    print('%5.1f-%5.1f  n=%3d  break=%2d  P=%.2f' % (lo, min(hi, 99), len(sel), nb, nb / len(sel)))

pi = len(bet) / len(gaps)
print('\n回合间先验 π=%.3f' % pi)

def kde(x, xs, bw):
    return float(np.mean(np.exp(-0.5 * ((x - xs) / bw) ** 2)) / (bw * np.sqrt(2 * np.pi)))

print('\n%6s %9s %9s %9s %10s' % ('Δ', 'f_in', 'f_be', 'P(be|Δ)', 'vs Δ=0.9'))
base = None
for d in [0.5, 0.6, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 2.0, 2.2, 2.5, 2.8, 3.2, 4.0, 5.0, 8.0]:
    fi = kde(d, inn, 0.20)
    fb = kde(d, bet, 2.0)
    p = pi * fb / (pi * fb + (1 - pi) * fi + 1e-12)
    if d == 0.9:
        base = p
    print('%6.1f %9.4f %9.4f %9.4f %9s' % (d, fi, fb, p, '' if base is None else '%.0fx' % (p / max(base, 1e-9))))

# 让 hazard 从 0.001 到 0.999：找出对应的 Δ 区间
print('\n--- 拟合 logistic(log Δ) 得到 hazard 拐点 ---')
x = np.log(gaps)
y = (kinds == 'be').astype(float)
w = np.ones_like(y)
for _ in range(50):  # 简单 IRLS
    p = 1 / (1 + np.exp(-(0.0 + 1.0 * 0)))
    break
# 直接用最小二乘近似 logistic 到 (x,y)
from itertools import product
best = None
for b0 in np.arange(-30, 5, 0.25):
    for b1 in np.arange(0.5, 20, 0.25):
        q = 1 / (1 + np.exp(-(b0 + b1 * x)))
        ll = float(np.sum(y * np.log(q + 1e-9) + (1 - y) * np.log(1 - q + 1e-9)))
        if best is None or ll > best[0]:
            best = (ll, b0, b1)
ll, b0, b1 = best
print('logit P = %.2f + %.2f·ln(Δ)   (loglik %.1f)' % (b0, b1, ll))
for d in [0.45, 0.6, 0.9, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2]:
    q = 1 / (1 + np.exp(-(b0 + b1 * np.log(d))))
    print('  Δ=%.2f  P(break)=%.3f' % (d, q))
