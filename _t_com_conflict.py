# 只读：诊断 _t_com_calib.py 里两个判据互相矛盾的原因
#   判据 B（垂心位移 = 锚点链长）指向 Z0 < 0.55
#   判据 C（单支撑中期垂心在支撑脚上方）指向 Z0 ≈ 0.85
# 先修锚点序列的排序 bug，再用一个**不需要 Z0** 的量判：髋中点与踩地踝的图像位移比。
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_com_fit.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('SEGS = ('))
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C, ZA = G['C'], G['ZA']
seg, at_z, ray, fmt = G['seg'], G['at_z'], G['ray'], G['fmt']
VID_W, VID_H = G['VID_W'], G['VID_H']

TID, T0, T1 = 1, 15.04, 19.30
EV = [(15.13, 'R', 'up'), (15.53, 'R', 'down'), (15.70, 'L', 'up'), (16.10, 'L', 'down'),
      (16.30, 'R', 'up'), (16.70, 'R', 'down'), (16.90, 'L', 'up'), (17.23, 'L', 'down'),
      (17.43, 'R', 'up'), (17.83, 'R', 'down'), (18.03, 'L', 'up'), (18.40, 'L', 'down'),
      (18.70, 'R', 'up'), (19.17, 'R', 'down')]

S = seg(TID, T0, T1)
ts = np.array([d['t'] for d in S])
hipM = np.array([d['hipM'] for d in S])
print('A 段 #%d：%s ~ %s，%d 帧' % (TID, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))

# ---- 修正后的锚点序列：段首锚点时间用 T0，不是该脚第一次离地的时刻 ----
PLANT = []
for foot in ('L', 'R'):
    key = 'anL' if foot == 'L' else 'anR'
    ups = [te for te, f, ev in EV if f == foot and ev == 'up']
    dns = [te for te, f, ev in EV if f == foot and ev == 'down']
    if ups:
        a = [d for d in S if T0 <= d['t'] <= ups[0] and d[key]]
        if len(a) >= 3:
            p = np.array([at_z(d[key][0], d[key][1], ZA) for d in a])
            PLANT.append((T0, foot, 'start', np.median(p[:, 0]), np.median(p[:, 1])))
    for k, tu in enumerate(ups):
        if k >= len(dns):
            break
        td = dns[k]
        nxt = ups[k + 1] if k + 1 < len(ups) else T1
        a = [d for d in S if td <= d['t'] <= min(nxt, T1) and d[key]]
        if len(a) >= 3:
            p = np.array([at_z(d[key][0], d[key][1], ZA) for d in a])
            PLANT.append((td, foot, 'land', np.median(p[:, 0]), np.median(p[:, 1])))
PLANT.sort(key=lambda r: r[0])
P = np.array([[r[3], r[4]] for r in PLANT])
TP = np.array([r[0] for r in PLANT])
print('\n=== 修正后的踩地踝锚点序列 ===')
for t, foot, kind, x, y in PLANT:
    print('  %s %s %-5s (%.3f, %.3f)' % (fmt(t), foot, kind, x, y))
dP = np.hypot(*(P[1:] - P[:-1]).T)
print('  相邻间距：' + ' '.join('%.3f' % v for v in dP))
print('  链长 %.3f m，平均 %.3f m（6 步）' % (dP.sum(), dP.mean()))

# ------------------------------------------------------------------
# §1 不需要 Z0 的检验：髋中点 vs 踩地踝的**图像位移**
#     同一段路上两点同速前进 ⇒ 图像位移应几乎相等
# ------------------------------------------------------------------
print('\n=== §1 髋中点 vs 踩地踝的图像位移（不需要 Z0）===')
print('  同一段路（相邻锚点时刻之间）里两点都前进同样的地面距离：')
print('%-16s %10s %10s %10s %10s' % ('区间', '髋Δu', '踝Δu', '比值u', '髋Δv/踝Δv'))
for k in range(len(PLANT) - 1):
    foot = PLANT[k + 1][1]
    key = 'anL' if foot == 'L' else 'anR'
    ta, tb = TP[k], TP[k + 1]
    ia = int(np.argmin(np.abs(ts - ta)))
    ib = int(np.argmin(np.abs(ts - tb)))
    if abs(ts[ia] - ta) > 0.05 or abs(ts[ib] - tb) > 0.05:
        continue
    du_h = (hipM[ib][0] - hipM[ia][0]) * VID_W
    dv_h = (hipM[ib][1] - hipM[ia][1]) * VID_H
    if not (S[ia][key] and S[ib][key]):
        continue
    du_a = (S[ib][key][0] - S[ia][key][0]) * VID_W
    dv_a = (S[ib][key][1] - S[ia][key][1]) * VID_H
    print('%-16s %10.1f %10.1f %10.3f %10.3f'
          % ('%s~%s' % (fmt(ta), fmt(tb)), du_h, du_a,
             du_h / du_a if abs(du_a) > 1 else float('nan'),
             dv_h / dv_a if abs(dv_a) > 1 else float('nan')))

# ------------------------------------------------------------------
# §2 深度比：髋（z=Z0）与踝（z=0.08）到相机的沿光轴深度
#     图像位移 ∝ 地面位移 / 深度 ⇒ 位移比 = 深度比
# ------------------------------------------------------------------
print('\n=== §2 深度比（图像位移比应等于深度比）===')
M3 = G['M3']
print('%-7s %12s %12s %10s' % ('Z0', '髋深度', '踝深度', '深度比'))
for Z0 in np.arange(0.55, 1.16, 0.05):
    X, Y = 4.7, 2.8           # A 段中段的地面位置
    # 沿光轴深度 = (P − C) 在光轴方向的分量
    fwd = M3[2, :] / np.linalg.norm(M3[2, :])
    dh = float((np.array([X, Y, Z0]) - C) @ fwd)
    da = float((np.array([X, Y, ZA]) - C) @ fwd)
    print('%-7.2f %12.3f %12.3f %10.3f' % (Z0, dh, da, dh / da))

# ------------------------------------------------------------------
# §3 关键：把髋中点图像轨迹按「深度比」换算成地面位移
#     地面位移 D 满足 Δu = f·D/depth ⇒ D = Δu·depth/f
#     直接用锚点链长反解 Z0：需要的深度比 = 垂心链长(用 Z0 投)/锚点链长 的倒数
# ------------------------------------------------------------------
print('\n=== §3 用锚点链长反解 Z0（修正锚点后重算判据 B）===')
print('%-7s %12s %12s %10s' % ('Z0', '垂心链长', '锚点链长', '比值'))
for Z0 in np.arange(0.40, 1.16, 0.05):
    Gc = np.array([at_z(u, v, Z0)[:2] for u, v in hipM])
    idx = []
    for tk in TP:
        i = int(np.argmin(np.abs(ts - tk)))
        if abs(ts[i] - tk) <= 0.05:
            idx.append(i)
    if len(idx) < 3:
        continue
    g = Gc[idx]
    dG = np.hypot(*(g[1:] - g[:-1]).T)
    print('%-7.2f %12.3f %12.3f %10.3f' % (Z0, dG.sum(), dP.sum(), dG.sum() / dP.sum()))

# ------------------------------------------------------------------
# §4 判据 C 到底在测什么？—— 拆开看
#     单支撑中期：髋中点图像点 vs 支撑踝图像点，垂心−踝 的**分量**
# ------------------------------------------------------------------
print('\n=== §4 判据 C 拆解：单支撑中期 垂心−支撑踝 的 X / Y 分量 ===')
singles = []
for foot in ('L', 'R'):
    ups = [te for te, f, ev in EV if f == foot and ev == 'up']
    dns = [te for te, f, ev in EV if f == foot and ev == 'down']
    for k in range(min(len(ups), len(dns))):
        if dns[k] - ups[k] > 0.25:
            singles.append((foot, ups[k], dns[k]))
print('%-7s %10s %10s %10s %10s' % ('Z0', 'ΔX中位', 'ΔY中位', '水平距', 'p90'))
for Z0 in np.arange(0.70, 1.01, 0.05):
    Gc = np.array([at_z(u, v, Z0)[:2] for u, v in hipM])
    dx, dy, rr = [], [], []
    for foot, a0, a1 in singles:
        tm = (a0 + a1) / 2
        i = int(np.argmin(np.abs(ts - tm)))
        if abs(ts[i] - tm) > 0.05:
            continue
        key = 'anL' if foot == 'L' else 'anR'
        if not S[i][key]:
            continue
        a = at_z(S[i][key][0], S[i][key][1], ZA)[:2]
        dx.append(Gc[i][0] - a[0])
        dy.append(Gc[i][1] - a[1])
        rr.append(float(np.hypot(*(Gc[i] - a))))
    if rr:
        print('%-7.2f %+10.3f %+10.3f %10.3f %10.3f'
              % (Z0, np.median(dx), np.median(dy), np.median(rr), np.percentile(rr, 90)))

# ------------------------------------------------------------------
# §5 走步方向与步长方向：锚点链是直线吗？垂心链是直线吗？
# ------------------------------------------------------------------
print('\n=== §5 锚点链 vs 垂心链的直线度（Z0=0.85）===')
Gc = np.array([at_z(u, v, 0.85)[:2] for u, v in hipM])
for tag, arr in (('锚点链（踩地踝）', P), ('垂心链 Z0=0.85', Gc)):
    c = arr.mean(axis=0)
    u, sv, vt = np.linalg.svd(arr - c)
    r = (arr - c) @ vt[1]
    dd = (arr - c) @ vt[0]
    print('  %-18s 主方向 (%.3f, %.3f)，沿主方向 %.3f m，偏离 中位 %.3f / 最大 %.3f m'
          % (tag, vt[0][0], vt[0][1], dd.max() - dd.min(),
             np.median(np.abs(r)), np.abs(r).max()))
print('  锚点链 X %.2f→%.2f（Δ %.2f），Y %.2f→%.2f（Δ %.2f）'
      % (P[0][0], P[-1][0], P[-1][0] - P[0][0], P[0][1], P[-1][1], P[-1][1] - P[0][1]))
