# 只读：修正「选错脚」的 bug 后，重做髋 vs 踝的图像位移检验，
#       并给判据 B / C 做不确定度估计。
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


def support_state(t):
    st = {'L': True, 'R': True}
    for te, foot, ev in EV:
        if t >= te:
            st[foot] = (ev == 'down')
    return st


S = seg(TID, T0, T1)
ts = np.array([d['t'] for d in S])
hipM = np.array([d['hipM'] for d in S])
print('A 段 #%d：%s ~ %s，%d 帧' % (TID, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))

# 锚点序列（修正版）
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

# ------------------------------------------------------------------
# §1 修正：区间内**一直踩地**的那只脚（之前误用了下一个锚点的脚 = 摆动脚）
# ------------------------------------------------------------------
print('\n=== §1 髋中点 vs 「区间内一直踩地的脚」的图像位移 ===')
print('  脚钉在地面 ⇒ 踝的图像位移应≈0；髋在前进 ⇒ 位移大。两者之差 = 步长的图像量')
print('%-16s %-4s %10s %10s %10s %10s' %
      ('区间', '支撑脚', '髋Δu', '踝Δu', '髋Δv', '踝Δv'))
for k in range(len(PLANT) - 1):
    ta, tb = TP[k], TP[k + 1]
    ia = int(np.argmin(np.abs(ts - ta)))
    ib = int(np.argmin(np.abs(ts - tb)))
    if abs(ts[ia] - ta) > 0.05 or abs(ts[ib] - tb) > 0.05:
        continue
    # 区间中点时刻仍支撑的脚
    tm = (ta + tb) / 2
    st = support_state(tm)
    cands = [f for f in ('L', 'R') if st[f]]
    if len(cands) != 1:
        # 双支撑，取两端都支撑的
        sa, sb = support_state(ta + 0.02), support_state(tb - 0.02)
        cands = [f for f in ('L', 'R') if sa[f] and sb[f]]
    if len(cands) != 1:
        continue
    foot = cands[0]
    key = 'anL' if foot == 'L' else 'anR'
    if not (S[ia][key] and S[ib][key]):
        continue
    du_h = (hipM[ib][0] - hipM[ia][0]) * VID_W
    dv_h = (hipM[ib][1] - hipM[ia][1]) * VID_H
    du_a = (S[ib][key][0] - S[ia][key][0]) * VID_W
    dv_a = (S[ib][key][1] - S[ia][key][1]) * VID_H
    print('%-16s %-4s %10.1f %10.1f %10.1f %10.1f'
          % ('%s~%s' % (fmt(ta), fmt(tb)), foot, du_h, du_a, dv_h, dv_a))

# ------------------------------------------------------------------
# §2 髋的图像位移 vs 锚点链长（不需要 Z0，纯图像）
#     髋中点图像轨迹的链长（相邻锚点时刻）应正比于真实地面链长
# ------------------------------------------------------------------
print('\n=== §2 髋中点图像链长 vs 踝图像链长（同一段路）===')
uh, ua = [], []
for k in range(len(PLANT) - 1):
    ta, tb = TP[k], TP[k + 1]
    ia = int(np.argmin(np.abs(ts - ta)))
    ib = int(np.argmin(np.abs(ts - tb)))
    if abs(ts[ia] - ta) > 0.05 or abs(ts[ib] - tb) > 0.05:
        continue
    tm = (ta + tb) / 2
    st = support_state(tm)
    cands = [f for f in ('L', 'R') if st[f]]
    if len(cands) != 1:
        sa, sb = support_state(ta + 0.02), support_state(tb - 0.02)
        cands = [f for f in ('L', 'R') if sa[f] and sb[f]]
    if len(cands) != 1:
        continue
    key = 'anL' if cands[0] == 'L' else 'anR'
    if not (S[ia][key] and S[ib][key]):
        continue
    uh.append(float(np.hypot(*(hipM[ib] - hipM[ia])) * VID_W))
    ua.append(float(np.hypot(*(np.array(S[ib][key]) - np.array(S[ia][key]))) * VID_W))
if uh:
    print('  髋中点图像链长合计 %.1f px；支撑踝图像链长合计 %.1f px（脚钉住 ⇒ 应远小于髋）'
          % (sum(uh), sum(ua)))
    print('  单段：髋 中位 %.1f px，支撑踝 中位 %.1f px'
          % (np.median(uh), np.median(ua)))

# ------------------------------------------------------------------
# §3 判据 C 的不确定度（bootstrap：逐段留一）
# ------------------------------------------------------------------
print('\n=== §3 判据 C「单支撑中期垂心过支撑脚上方」的不确定度 ===')
singles = []
for foot in ('L', 'R'):
    ups = [te for te, f, ev in EV if f == foot and ev == 'up']
    dns = [te for te, f, ev in EV if f == foot and ev == 'down']
    for k in range(min(len(ups), len(dns))):
        if dns[k] - ups[k] > 0.25:
            singles.append((foot, ups[k], dns[k]))
print('  单支撑区间 %d 个：' % len(singles))
for foot, a0, a1 in singles:
    print('    %s %s~%s（%.2f s）' % (foot, fmt(a0), fmt(a1), a1 - a0))


def critC(Z0, sub):
    Gc = np.array([at_z(u, v, Z0)[:2] for u, v in hipM])
    rr = []
    for foot, a0, a1 in sub:
        tm = (a0 + a1) / 2
        i = int(np.argmin(np.abs(ts - tm)))
        if abs(ts[i] - tm) > 0.05:
            continue
        key = 'anL' if foot == 'L' else 'anR'
        if not S[i][key]:
            continue
        a = at_z(S[i][key][0], S[i][key][1], ZA)[:2]
        rr.append(float(np.hypot(*(Gc[i] - a))))
    return np.median(rr) if rr else float('nan')


grid = np.arange(0.60, 1.11, 0.01)
full = [critC(z, singles) for z in grid]
zb = grid[int(np.nanargmin(full))]
print('  全 6 段：最优 Z0 = %.2f m（水平距 %.3f m）' % (zb, np.nanmin(full)))
print('  留一法（去掉一段后重找最优）：')
los = []
for k in range(len(singles)):
    sub = [s for i, s in enumerate(singles) if i != k]
    v = [critC(z, sub) for z in grid]
    z = grid[int(np.nanargmin(v))]
    los.append(z)
    print('    去掉 %s %s~%s：最优 Z0 = %.2f m' % (singles[k][0], fmt(singles[k][1]),
                                                 fmt(singles[k][2]), z))
if los:
    print('  留一法 Z0：均值 %.3f，标准差 %.3f，范围 %.2f ~ %.2f'
          % (np.mean(los), np.std(los), min(los), max(los)))

# 判据 C 的灵敏度
i85 = int(np.argmin(np.abs(grid - 0.85)))
print('  灵敏度：Z0 每变 0.01 m，水平距变 %.3f m（≈ %.2f m 纵深 / cm 髋高）'
      % (abs(full[i85 + 1] - full[i85 - 1]) / 2, abs(full[i85 + 1] - full[i85 - 1]) / 2 / 0.02 / 100))

# ------------------------------------------------------------------
# §4 判据 B 的不确定度（对步长做扰动）
# ------------------------------------------------------------------
print('\n=== §4 判据 B「垂心链长 = 锚点链长」的不确定度 ===')
dP = np.hypot(*(P[1:] - P[:-1]).T)


def critB(Z0):
    Gc = np.array([at_z(u, v, Z0)[:2] for u, v in hipM])
    idx = []
    for tk in TP:
        i = int(np.argmin(np.abs(ts - tk)))
        if abs(ts[i] - tk) <= 0.05:
            idx.append(i)
    g = Gc[idx]
    return float(np.hypot(*(g[1:] - g[:-1]).T).sum())


grid2 = np.arange(0.60, 1.11, 0.01)
vb = np.array([critB(z) for z in grid2])
# 比值 = 1 的位置（线性插值）
r = vb / dP.sum()
k = int(np.argmax(r < 1.0)) if (r < 1.0).any() else len(r) - 1
if k > 0:
    t = (r[k - 1] - 1.0) / (r[k - 1] - r[k])
    zb2 = grid2[k - 1] + t * (grid2[k] - grid2[k - 1])
else:
    zb2 = float('nan')
print('  比值=1 的 Z0 = %.3f m' % zb2)
print('  灵敏度：Z0 每变 0.01 m，链长变 %.3f m（占 %.2f%%）'
      % (abs(vb[int(np.argmin(np.abs(grid2 - 0.85)))] - vb[int(np.argmin(np.abs(grid2 - 0.84)))]),
         100.0 * abs(vb[int(np.argmin(np.abs(grid2 - 0.85)))] -
                     vb[int(np.argmin(np.abs(grid2 - 0.84)))]) / dP.sum()))
# 锚点噪声影响：每段锚点 ±0.05 m 随机扰动
rng = np.random.default_rng(0)
zs = []
for _ in range(400):
    Pp = P + rng.normal(0, 0.05, P.shape)
    d = np.hypot(*(Pp[1:] - Pp[:-1]).T).sum()
    rr = vb / d
    kk = int(np.argmax(rr < 1.0)) if (rr < 1.0).any() else len(rr) - 1
    if kk > 0:
        tt = (rr[kk - 1] - 1.0) / (rr[kk - 1] - rr[kk])
        zs.append(grid2[kk - 1] + tt * (grid2[kk] - grid2[kk - 1]))
zs = np.array(zs)
print('  锚点 ±0.05 m 随机扰动 400 次：Z0 中位 %.3f，p10 %.3f，p90 %.3f'
      % (np.median(zs), np.percentile(zs, 10), np.percentile(zs, 90)))

# ------------------------------------------------------------------
# §5 汇总
# ------------------------------------------------------------------
print('\n=== §5 汇总：各方法给出的髋高 ===')
print('  判据 B（垂心链长=锚点链长）      Z0 = %.2f m（锚点 ±0.05 m 扰动 → p10~p90 %.2f~%.2f）'
      % (zb2, np.percentile(zs, 10), np.percentile(zs, 90)))
print('  判据 C（单支撑中期垂心过支撑脚）  Z0 = %.2f m（留一法 %.2f~%.2f）'
      % (zb, min(los), max(los)))
print('  骨架链 DP（只用支撑腿）          Z0 = 0.84 m')
print('  C 段弹道（另一段素材）            Z0 = 0.85~1.10 m')
print('  判据 A（落地时刻 α∈[0,1]）       Z0 = 0.80~0.85 m 合法率最高（83%）')
