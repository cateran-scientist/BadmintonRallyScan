# 只读诊断：为什么 B 段（蹬跨步）的弹道拟合 325 个窗口全部退化？
# C 段（向后双脚起跳）已成立：g_eff = 10.76 ≈ 9.81，弹道残差 2.35 px vs 恒高 4.70 px。
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_constraint.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('# ====')
           and '§2' in src[i + 1])
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

seg, fmt = G['seg'], G['fmt']
fit_ballistic, proj, at_z, C = G['fit_ballistic'], G['proj'], G['at_z'], G['C']
VID_W, VID_H, G0 = G['VID_W'], G['VID_H'], G['G0']
cands = G['cands']

for name, tid, t0, t1 in (('B 蹬跨步', 37, 93.80, 94.80),
                          ('C 向后双脚起跳', 29, 88.60, 89.60)):
    S = seg(tid, t0, t1)
    ts = np.array([d['t'] for d in S])
    obs = np.array([d['hipM'] for d in S])
    print('\n=== %s：#%d，%s ~ %s，%d 帧 ==='
          % (name, tid, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))

    # 1) 退化原因统计
    reason = {}
    rows = []
    for i in range(len(S)):
        for j in range(i + 6, len(S)):
            rms, th, _ = fit_ballistic(ts[i:j + 1], obs[i:j + 1])
            X0, Y0, Z0, Vx, Vy, Vz = th[:6]
            why = []
            if not (0.45 <= Z0 <= 1.25):
                why.append('Z0越界')
            if abs(Vz) > 4.0:
                why.append('Vz越界')
            if np.hypot(Vx, Vy) > 9.0:
                why.append('水平速度越界')
            if not (-3.0 <= X0 <= 9.5 and -6.0 <= Y0 <= 18.0):
                why.append('位置越界')
            k = '+'.join(why) if why else '可接受'
            reason[k] = reason.get(k, 0) + 1
            rows.append((rms, i, j, th, k))
    print('  退化原因分布：')
    for k, v in sorted(reason.items(), key=lambda x: -x[1]):
        print('    %-24s %d' % (k, v))

    # 2) 逐帧看重心高度与双脚离地情况（用骨架链低/高分支中位）
    print('  逐帧（每 2 帧）：t / 髋中点图像(px) / 骨架链髋高候选 / 两踝地面读数')
    for k in range(0, len(S), 2):
        d = S[k]
        cs = cands(d)
        zl = [c['Zh'] for c in cs['L']]
        zr = [c['Zh'] for c in cs['R']]
        aL = at_z(*d['anL'], 0.0) if d['anL'] else None
        aR = at_z(*d['anR'], 0.0) if d['anR'] else None
        print('    %s  (%6.1f,%6.1f)  L:%s  R:%s  踝地面Y L:%s R:%s'
              % (fmt(d['t']), d['hipM'][0] * VID_W, d['hipM'][1] * VID_H,
                 '/'.join('%.2f' % z for z in zl) or '-',
                 '/'.join('%.2f' % z for z in zr) or '-',
                 '%.2f' % aL[1] if aL is not None else '-',
                 '%.2f' % aR[1] if aR is not None else '-'))

    # 3) 髋中点图像轨迹的竖直分量：对时间做二次拟合，看曲率对应多少 g
    print('  髋中点图像 y 的二次拟合（竖直位移 = 高度 + 纵深混合）：')
    for i, j in ((0, len(S) - 1),):
        tau = ts[i:j + 1] - ts[i]
        y = obs[i:j + 1, 1] * VID_H
        x = obs[i:j + 1, 0] * VID_W
        cy = np.polyfit(tau, y, 2)
        cx = np.polyfit(tau, x, 2)
        print('    全段 %s~%s：y 二次项 %.1f px/s²，x 二次项 %.1f px/s²'
              % (fmt(ts[i]), fmt(ts[j]), 2 * cy[0], 2 * cx[0]))
        print('    （参考：纯腾空 T=0.3s 顶点 0.11 m，若全部来自高度 ⇒ 竖直二次项应约 %.0f px/s²）'
              % (G0 * G['P'][1, 1] * 0.0 + 0.0))
