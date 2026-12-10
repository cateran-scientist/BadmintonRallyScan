# 只读：★ 用「垂心夹在前后两脚之间」标定髋高（零自由参数，不依赖骨架链）
#
# 依据（走步的基本运动学）：
#   1. 支撑脚钉在地面一点，踝高 z_a=0.08 已知（_t_stance_chain.py §7 已独立验证：
#      反解踝高中位 0.077~0.082 m，射线脱靶 0.006~0.054 m）
#      ⇒ 每次落地时刻 t_k，踩地踝的地面位置 P_k 是**绝对锚点**。
#   2. 走步时重心始终在「后脚—前脚」之间（单支撑期垂心过支撑脚上方）。
#      ⇒ 在落地时刻 t_k，垂心 G(t_k) 应落在 P_{k-1} 与 P_k 的连线上，凸系数 α ∈ [0,1]。
#   3. 垂心走过的总距离 = 踩地踝走过的总距离（同为 6 个步长）。
#
# 唯一未知量：髋高 Z0（把髋中点图像点沿视线投到 z=Z0 平面）。
# 扫描 Z0，看 α 是否落在 [0,1]、总位移是否相等。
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
print('A 段 #%d：%s ~ %s，%d 帧' % (TID, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))
print('相机 C = (%.2f, %.2f, %.2f) m；踝高 z_a = %.2f m' % (C[0], C[1], C[2], ZA))

# ---- 踩地踝的绝对锚点序列 P_k ----
# 每个「落地」事件之后到该脚下一次「离地」之前，该脚踩地；取该段踝地面读数的中位
PLANT = []
for foot in ('L', 'R'):
    key = 'anL' if foot == 'L' else 'anR'
    ups = [te for te, f, ev in EV if f == foot and ev == 'up']
    dns = [te for te, f, ev in EV if f == foot and ev == 'down']
    if ups:
        a = [d for d in S if T0 <= d['t'] <= ups[0] and d[key]]
        if len(a) >= 3:
            p = np.array([at_z(d[key][0], d[key][1], ZA) for d in a])
            PLANT.append((ups[0], foot, 'start', np.median(p[:, 0]), np.median(p[:, 1])))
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
print('\n=== 踩地踝锚点序列（绝对，不涉及髋高）===')
for t, foot, kind, x, y in PLANT:
    print('  %s %s %-5s (%.3f, %.3f)' % (fmt(t), foot, kind, x, y))
P = np.array([[r[3], r[4]] for r in PLANT])
TP = np.array([r[0] for r in PLANT])
dP = np.hypot(*(P[1:] - P[:-1]).T)
print('  相邻锚点间距：' + ' '.join('%.3f' % v for v in dP))
print('  锚点链总长 %.3f m，平均 %.3f m' % (dP.sum(), dP.mean()))

# 髋中点图像轨迹
ts = np.array([d['t'] for d in S])
hipM = np.array([d['hipM'] for d in S])


def com_ground(Z0):
    return np.array([at_z(u, v, Z0)[:2] for u, v in hipM])


# ------------------------------------------------------------------
# §1 判据 A：落地时刻垂心应落在「上一锚点 → 本锚点」之间（凸系数 α ∈ [0,1]）
# ------------------------------------------------------------------
print('\n=== §1 判据 A：落地时刻垂心夹在前后两脚之间（α∈[0,1] 才合法）===')
print('%-7s %8s %8s %8s %8s %8s %8s' %
      ('Z0', 'α中位', 'α最小', 'α最大', '越界帧', '偏离垂距', '合法率'))
best = []
for Z0 in np.arange(0.55, 1.16, 0.05):
    Gc = com_ground(Z0)
    al, off, bad = [], [], 0
    for k in range(1, len(PLANT)):
        tk = TP[k]
        i = int(np.argmin(np.abs(ts - tk)))
        if abs(ts[i] - tk) > 0.05:
            continue
        g = Gc[i]
        a, b = P[k - 1], P[k]
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-6:
            continue
        alpha = float(((g - a) @ ab) / L2)
        perp = float(abs((g - a)[0] * ab[1] - (g - a)[1] * ab[0]) / math.sqrt(L2))
        al.append(alpha)
        off.append(perp)
        if not (-0.05 <= alpha <= 1.05):
            bad += 1
    if not al:
        continue
    al = np.array(al)
    okr = 100.0 * (len(al) - bad) / len(al)
    best.append((okr, -np.median(off), Z0))
    print('%-7.2f %+8.3f %+8.3f %+8.3f %8d %8.3f %7.0f%%'
          % (Z0, np.median(al), al.min(), al.max(), bad, np.median(off), okr))

# ------------------------------------------------------------------
# §2 判据 B：垂心总位移 = 锚点链总长
# ------------------------------------------------------------------
print('\n=== §2 判据 B：垂心总位移 vs 锚点链总长（应相等）===')
print('%-7s %12s %12s %10s' % ('Z0', '垂心位移', '锚点链长', '比值'))
for Z0 in np.arange(0.55, 1.16, 0.05):
    Gc = com_ground(Z0)
    # 在锚点时刻上取垂心，算链长（与锚点链同口径）
    idx = [int(np.argmin(np.abs(ts - tk))) for tk in TP]
    idx = [i for i, tk in zip(idx, TP) if abs(ts[i] - tk) <= 0.05]
    if len(idx) < 3:
        continue
    g = Gc[idx]
    dG = np.hypot(*(g[1:] - g[:-1]).T)
    print('%-7.2f %12.3f %12.3f %10.3f'
          % (Z0, dG.sum(), dP.sum(), dG.sum() / dP.sum()))

# ------------------------------------------------------------------
# §3 判据 C：单支撑中期垂心应在支撑脚正上方附近
# ------------------------------------------------------------------
print('\n=== §3 判据 C：单支撑中期垂心与支撑踝的水平距（越小越好）===')


def support_state(t):
    st = {'L': True, 'R': True}
    for te, foot, ev in EV:
        if t >= te:
            st[foot] = (ev == 'down')
    return st


singles = [(foot, a0, a1) for foot, a0, a1 in
           [(f, a0, a1) for f in ('L', 'R')
            for a0, a1 in zip([te for te, ff, ev in EV if ff == f and ev == 'up'],
                              [te for te, ff, ev in EV if ff == f and ev == 'down'])]
           if a1 - a0 > 0.25]
print('%-7s %12s %12s %12s' % ('Z0', '中期水平距', 'p10', 'p90'))
for Z0 in np.arange(0.55, 1.16, 0.05):
    Gc = com_ground(Z0)
    rr = []
    for foot, a0, a1 in singles:
        tm = (a0 + a1) / 2
        i = int(np.argmin(np.abs(ts - tm)))
        if abs(ts[i] - tm) > 0.05:
            continue
        key = 'anL' if foot == 'L' else 'anR'
        d = S[i]
        if not d[key]:
            continue
        a = at_z(d[key][0], d[key][1], ZA)[:2]
        rr.append(float(np.hypot(*(Gc[i] - a))))
    if rr:
        print('%-7.2f %12.3f %12.3f %12.3f'
              % (Z0, np.median(rr), np.percentile(rr, 10), np.percentile(rr, 90)))

# ------------------------------------------------------------------
# §4 三个判据汇总打分
# ------------------------------------------------------------------
print('\n=== §4 三判据汇总 ===')
print('%-7s %10s %10s %10s %10s' % ('Z0', 'α合法率', '位移比', '中期距', '综合'))
for Z0 in np.arange(0.55, 1.16, 0.05):
    Gc = com_ground(Z0)
    # A
    al, bad, n = [], 0, 0
    for k in range(1, len(PLANT)):
        i = int(np.argmin(np.abs(ts - TP[k])))
        if abs(ts[i] - TP[k]) > 0.05:
            continue
        g = Gc[i]
        a, b = P[k - 1], P[k]
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-6:
            continue
        alpha = float(((g - a) @ ab) / L2)
        al.append(alpha)
        n += 1
        if not (-0.05 <= alpha <= 1.05):
            bad += 1
    okA = 100.0 * (n - bad) / max(1, n)
    # B
    idx = [int(np.argmin(np.abs(ts - tk))) for tk in TP]
    idx = [i for i, tk in zip(idx, TP) if abs(ts[i] - tk) <= 0.05]
    g = Gc[idx]
    dG = np.hypot(*(g[1:] - g[:-1]).T)
    ratio = dG.sum() / dP.sum()
    # C
    rr = []
    for foot, a0, a1 in singles:
        tm = (a0 + a1) / 2
        i = int(np.argmin(np.abs(ts - tm)))
        if abs(ts[i] - tm) > 0.05:
            continue
        key = 'anL' if foot == 'L' else 'anR'
        if not S[i][key]:
            continue
        a = at_z(S[i][key][0], S[i][key][1], ZA)[:2]
        rr.append(float(np.hypot(*(Gc[i] - a))))
    mid = np.median(rr) if rr else float('nan')
    score = (100.0 - okA) + 100.0 * abs(ratio - 1.0) + 100.0 * mid
    print('%-7.2f %9.0f%% %10.3f %10.3f %10.1f' % (Z0, okA, ratio, mid, score))

# ------------------------------------------------------------------
# §5 对照：现状 v3 脚点在同一套判据下的表现
# ------------------------------------------------------------------
print('\n=== §5 对照：现状 v3 脚点（Z0=0）===')
Gv = np.array([at_z(d['foot'][0], d['foot'][1], 0.0)[:2] for d in S])
al, bad, n = [], 0, 0
for k in range(1, len(PLANT)):
    i = int(np.argmin(np.abs(ts - TP[k])))
    if abs(ts[i] - TP[k]) > 0.05:
        continue
    g = Gv[i]
    a, b = P[k - 1], P[k]
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-6:
        continue
    alpha = float(((g - a) @ ab) / L2)
    al.append(alpha)
    n += 1
    if not (-0.05 <= alpha <= 1.05):
        bad += 1
idx = [int(np.argmin(np.abs(ts - tk))) for tk in TP]
idx = [i for i, tk in zip(idx, TP) if abs(ts[i] - tk) <= 0.05]
gv = Gv[idx]
dG = np.hypot(*(gv[1:] - gv[:-1]).T)
print('  α 中位 %+.3f（%+.3f ~ %+.3f），越界 %d/%d（合法率 %.0f%%）'
      % (np.median(al), min(al), max(al), bad, n, 100.0 * (n - bad) / max(1, n)))
print('  垂心(v3)链长 %.3f m vs 锚点链长 %.3f m，比值 %.3f'
      % (dG.sum(), dP.sum(), dG.sum() / dP.sum()))
