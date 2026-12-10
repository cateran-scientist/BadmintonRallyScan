# 只读：几何灵敏度 —— 重心高度变化在图像上到底能产生多少像素？
# 这决定「弹道约束」在哪片场地可用、在哪片场地注定失效。
from pathlib import Path

import math

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_constraint.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('# ====')
           and '§2' in src[i + 1])
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

P, C, proj, at_z, seg, fmt = G['P'], G['C'], G['proj'], G['at_z'], G['seg'], G['fmt']
VID_W, VID_H, G0 = G['VID_W'], G['VID_H'], G['G0']

print('相机中心 C = (%.2f, %.2f, %.2f) m' % (C[0], C[1], C[2]))
print('\n=== 灵敏度：重心高度变化 1 cm → 图像竖直位移多少 px？===')
print('%-14s %12s %14s %14s %16s' % ('地面位置', '相机距', '1cm高→px', '1cm纵深→px',
                                      '腾空0.15s顶点2.8cm'))
for Y in (2.0, 3.0, 4.0, 6.7, 9.5, 12.6):
    X = 3.05
    u0, v0 = (float(a) for a in proj(X, Y, 0.85))
    u1, v1 = (float(a) for a in proj(X, Y, 0.86))
    u2, v2 = (float(a) for a in proj(X, Y + 0.01, 0.85))
    dz = abs(v1 - v0) * VID_H
    dy = abs(v2 - v0) * VID_H
    dist = float(math.sqrt((X - C[0]) ** 2 + (Y - C[1]) ** 2 + (0.85 - C[2]) ** 2))
    print('Y=%-11.1f %10.1f m %12.3f %14.3f %14.2f px'
          % (Y, dist, dz, dy, dz * 2.8))

print('\n=== 关键对比：腾空段在图像上的「抛物线幅度」 vs 关键点噪声 ===')
print('（髋中点关键点噪声按 σ≈2.5 px 估；幅度 = 顶点高度 × 上表灵敏度）')
print('%-14s %10s %10s %10s %12s' % ('地面位置', 'T=0.15s', 'T=0.20s', 'T=0.30s', 'T=0.40s'))
for Y in (2.0, 3.0, 4.0, 6.7, 9.5, 12.6):
    X = 3.05
    u0, v0 = (float(a) for a in proj(X, Y, 0.85))
    u1, v1 = (float(a) for a in proj(X, Y, 0.86))
    dz = abs(v1 - v0) * VID_H / 0.01          # px 每米
    row = []
    for T in (0.15, 0.20, 0.30, 0.40):
        apex = G0 * T * T / 8.0               # 腾空顶点高度（m）
        row.append(dz * apex)
    print('Y=%-11.1f %9.2f px %9.2f px %9.2f px %10.2f px' % (Y, *row))

print('\n=== 三段实测：髋中点图像竖直位移的起伏幅度 ===')
for name, tid, t0, t1 in (('A 走 6 步', 1, 15.04, 18.60),
                          ('B 蹬跨步', 37, 93.80, 94.80),
                          ('C 向后双脚起跳', 29, 88.60, 89.60)):
    S = seg(tid, t0, t1)
    ts = np.array([d['t'] for d in S])
    obs = np.array([d['hipM'] for d in S])
    u = obs[:, 0] * VID_W
    v = obs[:, 1] * VID_H
    # 去掉线性趋势后的残差起伏（= 高度变化 + 纵深非匀速 的混合）
    A = np.vstack([np.ones(len(ts)), ts - ts[0]]).T
    ru = u - A @ np.linalg.lstsq(A, u, rcond=None)[0]
    rv = v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    print('  %-12s %d 帧  x 范围 %.0f px、y 范围 %.0f px；'
          '去趋势后 x 起伏 中位 %.1f / 最大 %.1f px，y 起伏 中位 %.1f / 最大 %.1f px'
          % (name, len(S), u.max() - u.min(), v.max() - v.min(),
             np.median(np.abs(ru)), np.abs(ru).max(),
             np.median(np.abs(rv)), np.abs(rv).max()))
    # 逐帧噪声底
    du = np.hypot(np.diff(u), np.diff(v))
    print('               帧间位移 中位 %.2f px，p10 %.2f px（下界≈噪声）'
          % (np.median(du), np.percentile(du, 10)))
