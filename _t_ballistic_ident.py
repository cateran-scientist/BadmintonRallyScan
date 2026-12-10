# 只读：弹道拟合的参数可辨识性（profile likelihood）
# C 段解出 Z0 = 1.012 m、腾空顶点 1.19 m，**超过腿长物理上限**（Ls+Lt+z_a = 0.94 m）。
# 必须查：固定 Z0 扫一遍，其余 5 参数重拟合，残差曲线是否唯一最小？
# 若残差曲线平坦 ⇒ 参数不唯一，Z0 不可信；若陡峭 ⇒ Z0 被钉住，可用来定分支。
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_constraint.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('# ====')
           and '§2' in src[i + 1])
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

proj, at_z, seg, fmt, lm = G['proj'], G['at_z'], G['seg'], G['fmt'], G['lm']
VID_W, VID_H, G0 = G['VID_W'], G['VID_H'], G['G0']
cands = G['cands']
LS, LT, ZA = G['LS'], G['LT'], G['ZA']

ZH_MAX = LS + LT + ZA          # 腿伸直时的髋高上限
print('腿长假设 Ls=Lt=%.2f ⇒ 髋高物理上限 %.2f m' % (LS, ZH_MAX))


def fit_fixed_z0(ts, obs, Z0):
    tau = ts - ts[0]

    def res(th):
        X0, Y0, Vx, Vy, Vz = th
        X = X0 + Vx * tau
        Y = Y0 + Vy * tau
        Z = Z0 + Vz * tau - 0.5 * G0 * tau * tau
        u, v = proj(X, Y, Z)
        return np.concatenate([(u - obs[:, 0]) * VID_W, (v - obs[:, 1]) * VID_H])

    best = None
    gp = np.array([at_z(o[0], o[1], Z0) for o in obs])
    A = np.vstack([np.ones(len(tau)), tau]).T
    cx = np.linalg.lstsq(A, gp[:, 0], rcond=None)[0]
    cy = np.linalg.lstsq(A, gp[:, 1], rcond=None)[0]
    for Vz0 in (-1.0, 0.0, 1.0, 2.0):
        th, r = lm(res, [cx[0], cy[0], cx[1], cy[1], Vz0])
        rms = math.sqrt(float(r @ r) / len(r))
        if best is None or rms < best[0]:
            best = (rms, th)
    return best


for name, tid, t0, t1, wi, wj in (('C 向后双脚起跳', 29, 88.60, 89.60, None, None),):
    S = seg(tid, t0, t1)
    ts = np.array([d['t'] for d in S])
    obs = np.array([d['hipM'] for d in S])
    # 与 _t_constraint 相同的最佳窗口
    i = min(range(len(S)), key=lambda k: abs(ts[k] - 89.00))
    j = min(range(len(S)), key=lambda k: abs(ts[k] - 89.23))
    ts, obs = ts[i:j + 1], obs[i:j + 1]
    print('\n=== %s 窗口 %s~%s（%d 帧）===' % (name, fmt(ts[0]), fmt(ts[-1]), len(ts)))

    # 噪声底：残差自由度修正
    dof = 2 * len(ts) - 6
    print('  观测 %d 个（2×%d 帧），6 参数 ⇒ 自由度 %d' % (2 * len(ts), len(ts), dof))

    print('\n  固定 Z0 扫描（其余 5 参数重拟合）：')
    print('  %8s %10s %10s %10s %12s' % ('Z0 (m)', '残差px', 'Vz m/s', '|V水平|', '顶点高 m'))
    rows = []
    for Z0 in np.arange(0.55, 1.36, 0.05):
        rms, th = fit_fixed_z0(ts, obs, Z0)
        apex = Z0 + max(0.0, th[4]) ** 2 / (2 * G0)
        rows.append((Z0, rms, th))
        print('  %8.2f %10.2f %10.2f %10.2f %12.3f'
              % (Z0, rms, th[4], math.hypot(th[2], th[3]), apex))
    best = min(rows, key=lambda r: r[1])
    print('\n  最小残差在 Z0 = %.2f m（残差 %.2f px）' % (best[0], best[1]))
    # 残差相对最小值上升不到 10% 的 Z0 区间 = 不可辨识区间
    ok = [r[0] for r in rows if r[1] <= best[1] * 1.10]
    print('  残差 ≤ 1.10×最小值的 Z0 区间：%.2f ~ %.2f m（宽 %.2f m）'
          % (min(ok), max(ok), max(ok) - min(ok)))
    print('  ⇒ 这个宽度换算成地面纵深误差约 %.2f m'
          % ((max(ok) - min(ok)) * 4.5))

    # 骨架链候选区间
    cz = [sorted(c['Zh'] for c in cands(d)['L'] + cands(d)['R']) for d in S[i:j + 1]]
    allz = [z for zs in cz for z in zs]
    print('\n  同窗口骨架链髋高候选：%.3f ~ %.3f m（中位 %.3f）'
          % (min(allz), max(allz), np.median(allz)))
    print('  物理上限 %.2f m；弹道最优点是否超上限：%s'
          % (ZH_MAX, '是 ★' if best[0] > ZH_MAX else '否'))
