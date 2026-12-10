# -*- coding: utf-8 -*-
"""护膝在腿轴上的位置（2026-12-10 12:4x）

目的：用户要把腿分成「大腿上部 / 膝盖 / 小腿下部」三段，膝盖段的上下边界要用
郭和张华的护膝实物位置定，而不是拍脑袋按腿长等分。

做法：一条腿 = 髋→膝（大腿，24 细带，t∈[0,1]）接 膝→踝（小腿，24 细带，s∈[0,1]）。
定义腿轴 u = t/2（大腿，0→0.5）、u = 0.5 + s/2（小腿，0.5→1），u=0.5 就是膝点。
逐细带取该人**所有段所有帧**的中位 (L,a,b)，看 L 沿 u 的剖面：
护膝（张华白色 / 郭深色）会在膝点两侧形成一段与上下都不同的平台。
"""
import numpy as np

import _t_paths as P

VAR = 'ylp640_256'
z = np.load(P.out('fine_seg_%s.npz' % VAR), allow_pickle=True)
F, FN, DONE, META = z['f'], z['fn'], z['done'], z['meta']
NF_T, NF_L, NF_F = int(z['nf_t']), int(z['nf_l']), int(z['nf_f'])
HN, _LB = P.load_idlab(VAR)
who = META[:, 3].astype(int)

O_TH_L = NF_T
O_TH_R = NF_T + NF_L
O_SH_L = NF_T + 2 * NF_L
O_SH_R = NF_T + 3 * NF_L

TARGETS = ['张华', '郭']


def profile(w, side):
    """该人该侧腿轴的 (u, L, a, b, 像素中位)"""
    o_th = O_TH_L if side == 'L' else O_TH_R
    o_sh = O_SH_L if side == 'L' else O_SH_R
    rows = []
    for j in range(NF_L):
        u = 0.5 * (j + 0.5) / NF_L
        rows.append((u, 'thigh', o_th + j))
    for j in range(NF_L):
        u = 0.5 + 0.5 * (j + 0.5) / NF_L
        rows.append((u, 'shin', o_sh + j))
    out = []
    for u, part, idx in rows:
        ok = (who == w) & DONE & (FN[:, idx] > 0) & np.isfinite(F[:, idx, 0])
        if ok.sum() < 20:
            out.append((u, part, np.nan, np.nan, np.nan, 0))
            continue
        med = np.median(F[ok, idx, :], 0)
        out.append((u, part, med[0], med[1], med[2], float(np.median(FN[ok, idx]))))
    return out


for nm in TARGETS:
    w = [i for i, x in enumerate(HN) if x == nm]
    if not w:
        print('找不到人名', nm, HN)
        continue
    w = w[0]
    for side in ('L', 'R'):
        pr = profile(w, side)
        print('=' * 88)
        print('%s  %s 侧腿轴剖面（u=0.5 是膝点；L 是亮度 0~255）' % (nm, side))
        print('  u     部位     L      a      b     像素')
        for u, part, L_, a_, b_, px in pr:
            mark = ''
            if 0.35 <= u <= 0.65:
                mark = '  ←'
            print('  %.3f  %-6s %6.1f %6.1f %6.1f %6.0f%s'
                  % (u, part, L_, a_, b_, px, mark))
        # 用「膝点附近 0.28~0.42 / 0.58~0.72 之外的基准」做台阶检测
        Ls = np.array([r[2] for r in pr]); us = np.array([r[0] for r in pr])
        base_th = np.nanmedian(Ls[(us < 0.40)])
        base_sh = np.nanmedian(Ls[(us > 0.60)])
        print('  基准：大腿侧 L≈%.1f，小腿侧 L≈%.1f（差 %.1f）' % (base_th, base_sh, base_sh - base_th))
        # 找连续偏离两侧基准 >12 的区间
        dev = np.minimum(np.abs(Ls - base_th), np.abs(Ls - base_sh))
        hit = dev > 12
        print('  偏离两侧基准 >12 的细带：%s'
              % ('、'.join('%.3f(L=%.0f)' % (us[i], Ls[i]) for i in np.where(hit)[0]) or '无'))
print()
print('注：脚（u>1）不在本剖面里；u<0.15 受短裤下摆影响大，未参与基准。')
