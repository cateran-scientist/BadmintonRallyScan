# -*- coding: utf-8 -*-
"""间隔的生成模型：真实间隔 × 漏检膨胀 → 机器看到的间隔

真实回合内间隔 ~ Gamma(alpha, theta)（用 74 个人标间隔拟合：均值 0.99、sd 0.29）
漏 k 拍 → 观察到的间隔是 k+1 个真实间隔之和 ~ Gamma((k+1)alpha, theta)
k ~ 几何分布，P(k)=(1-r)^k r，r = 击球召回率
再看它在 π 先验下与「回合间间隔」竞争，得到 P(边界 | 观察间隔)
"""
import numpy as np

# 人标回合内间隔（74 个）
IN = np.array([0.54, 0.56, 0.56, 0.57, 0.62, 0.63, 0.65, 0.65, 0.66, 0.67, 0.68,
               0.70, 0.70, 0.71, 0.72, 0.72, 0.73, 0.74, 0.76, 0.76, 0.78, 0.78,
               0.80, 0.81, 0.81, 0.82, 0.83, 0.83, 0.84, 0.85, 0.86, 0.86, 0.87,
               0.87, 0.88, 0.89, 0.89, 0.91, 0.92, 0.94, 0.94, 0.97, 0.99, 1.00,
               1.06, 1.07, 1.07, 1.08, 1.09, 1.09, 1.12, 1.13, 1.16, 1.21, 1.21,
               1.22, 1.22, 1.22, 1.25, 1.30, 1.32, 1.33, 1.33, 1.34, 1.34, 1.34,
               1.40, 1.43, 1.45, 1.48, 1.48, 1.49, 1.59, 1.78])
BE = np.array([3.25, 3.75, 4.34, 5.76, 5.97, 6.58, 7.63, 7.65, 9.20, 10.37,
               10.49, 12.61, 27.13, 34.52])

m, v = IN.mean(), IN.var()
alpha, theta = m * m / v, v / m
print('回合内 Gamma 拟合：均值 %.2f  sd %.2f  alpha=%.1f theta=%.3f' % (m, v ** .5, alpha, theta))
print('回合间：中位 %.2f  几何均值 %.2f' % (np.median(BE), np.exp(np.log(BE).mean())))


def gamma_pdf(x, k, th):
    from math import lgamma
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    ok = x > 0
    out[ok] = np.exp((k - 1) * np.log(x[ok]) - x[ok] / th - lgamma(k) - k * np.log(th))
    return out


def f_in_observed(x, r, kmax=8):
    """机器看到的回合内间隔密度（含漏检膨胀）"""
    f = np.zeros_like(np.asarray(x, float))
    p = r
    for k in range(0, kmax + 1):
        f += p * gamma_pdf(x, alpha * (k + 1), theta)
        p *= (1 - r)
    return f


def f_between(x):
    """回合间间隔：对数正态（中位 7.9，对数 sd 0.75）"""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    ok = x > 0
    z = (np.log(x[ok]) - np.log(7.9)) / 0.75
    out[ok] = np.exp(-0.5 * z * z) / (x[ok] * 0.75 * np.sqrt(2 * np.pi))
    return out


def post(d, r, pi=0.15):
    fi, fb = f_in_observed(np.array([d]), r)[0], f_between(np.array([d]))[0]
    return pi * fb / (pi * fb + (1 - pi) * fi + 1e-30)


print('\n%6s %10s %10s %10s' % ('Δ', 'r=0.51', 'r=0.75', 'r=0.95'))
for d in [0.9, 1.5, 1.8, 2.0, 2.2, 2.5, 3.0, 3.5, 4.0, 4.3, 5.0, 6.0]:
    print('%6.1f %10.3f %10.3f %10.3f' % (d, post(d, .51), post(d, .75), post(d, .95)))

for r in (0.51, 0.65, 0.80, 0.95):
    xs = np.arange(0.5, 12, 0.01)
    ps = np.array([post(d, r) for d in xs])
    k = int(np.argmax(ps >= 0.5))
    print('r=%.2f  P=0.5 的拐点 ≈ %.2fs   P(2.2)=%.2f  P(3.0)=%.2f'
          % (r, xs[k], post(2.2, r), post(3.0, r)))

# 用机器实际间隔分布验证：166 个机标拍的间隔，看看有多少落在哪个区间
import json
st = json.load(open('app_state.json', encoding='utf-8'))
kk = [k for k in st if k.lower().endswith('annot.mp4')][0]
A = np.array(sorted(float(h[0]) if isinstance(h, list) else float(h) for h in st[kk]['auto_hits']))
d = np.diff(A)
print('\n机标间隔 %d 个：中位 %.2f  p90 %.2f  max %.2f' % (len(d), np.median(d), np.percentile(d, 90), d.max()))
for lo, hi in [(0, .45), (.45, .8), (.8, 1.2), (1.2, 1.8), (1.8, 2.5), (2.5, 3.5), (3.5, 5), (5, 99)]:
    print('  %4.1f-%4.1f : %d' % (lo, hi, int(((d >= lo) & (d < hi)).sum())))
