# -*- coding: utf-8 -*-
"""画护膝在腿轴上的亮度剖面（sig/knee_profile.png）

数据来源与 `_t_knee_probe.py` 相同：腿轴 u = t/2（大腿 0→0.5）+ 0.5 + s/2（小腿 0.5→1），
u=0.5 是膝点。逐细带取该人所有段所有帧的 L 中位。
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import _t_paths as P

VAR = 'ylp640_256'
z = np.load(P.out('fine_seg_%s.npz' % VAR), allow_pickle=True)
F, FN, DONE, META = z['f'], z['fn'], z['done'], z['meta']
NF_T, NF_L, NF_F = int(z['nf_t']), int(z['nf_l']), int(z['nf_f'])
HN, _LB = P.load_idlab(VAR)
who = META[:, 3].astype(int)

O = {'L': (NF_T, NF_T + 2 * NF_L), 'R': (NF_T + NF_L, NF_T + 3 * NF_L)}
COL = {'张华': ((235, 60, 60), (240, 140, 140)), '郭': ((60, 60, 235), (140, 140, 240))}

W, H = 1180, 620
L0, R0 = 96, W - 40
T0, B0 = 146, H - 78
UMIN, UMAX = 0.10, 0.95
LMAX = 210

img = Image.new('RGB', (W, H), (18, 18, 20))
d = ImageDraw.Draw(img)
FB = 'C:/Windows/Fonts/msyhbd.ttc'
F1 = 'C:/Windows/Fonts/msyh.ttc'
f_t = ImageFont.truetype(FB, 23)
f_h = ImageFont.truetype(FB, 16)
f_l = ImageFont.truetype(F1, 15)
f_s = ImageFont.truetype(F1, 13)


def X(u):
    return L0 + (u - UMIN) / (UMAX - UMIN) * (R0 - L0)


def Y(v):
    return B0 - v / LMAX * (B0 - T0)


# 护膝区间底色（u 0.33~0.69）
d.rectangle([X(0.33), T0 - 8, X(0.69), B0], fill=(34, 30, 34))
d.text((X(0.345), T0 + 6), '护膝实测区间  u 0.33 – 0.69', font=f_s, fill=(158, 158, 158))

# 网格
for v in range(0, 201, 50):
    d.line([L0, Y(v), R0, Y(v)], fill=(44, 44, 48), width=1)
    d.text((L0 - 44, Y(v) - 8), str(v), font=f_s, fill=(120, 120, 120))
for u in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
    d.line([X(u), T0, X(u), B0], fill=(40, 40, 44), width=1)
    d.text((X(u) - 12, B0 + 8), '%.1f' % u, font=f_s, fill=(120, 120, 120))

# 膝点
d.line([X(0.5), T0 - 8, X(0.5), B0], fill=(120, 110, 60), width=2)
d.text((X(0.5) + 6, T0 + 30), '膝点 u=0.5', font=f_h, fill=(200, 180, 110))

# 部位分隔
d.text((X(0.30) - 30, B0 + 30), '← 大腿（短裤）', font=f_l, fill=(130, 130, 130))
d.text((X(0.70), B0 + 30), '小腿（护膝下缘 → 袜 / 皮肤）→', font=f_l, fill=(130, 130, 130))


def curve(nm, side):
    w = [i for i, x in enumerate(HN) if x == nm][0]
    o_th, o_sh = O[side]
    us, Ls = [], []
    for j in range(NF_L):
        idx = o_th + j
        ok = (who == w) & DONE & (FN[:, idx] > 0) & np.isfinite(F[:, idx, 0])
        us.append(0.5 * (j + 0.5) / NF_L)
        Ls.append(float(np.median(F[ok, idx, 0])) if ok.sum() >= 20 else np.nan)
    for j in range(NF_L):
        idx = o_sh + j
        ok = (who == w) & DONE & (FN[:, idx] > 0) & np.isfinite(F[:, idx, 0])
        us.append(0.5 + 0.5 * (j + 0.5) / NF_L)
        Ls.append(float(np.median(F[ok, idx, 0])) if ok.sum() >= 20 else np.nan)
    return np.array(us), np.array(Ls)


leg = []
for nm in ('张华', '郭'):
    for si, side in enumerate(('L', 'R')):
        us, Ls = curve(nm, side)
        c = COL[nm][0] if side == 'L' else COL[nm][1]
        pts = [(X(u), Y(v)) for u, v in zip(us, Ls) if np.isfinite(v) and u >= UMIN]
        d.line(pts, fill=c, width=3 if side == 'L' else 2, joint='curve')
        leg.append((nm, side, c))

# 图例
x = L0
for nm, side, c in leg:
    d.line([x, 96, x + 26, 96], fill=c, width=3)
    d.text((x + 32, 88), '%s %s 侧' % (nm, side), font=f_h, fill=(210, 210, 210))
    x += 150

d.text((L0, 16), '护膝在腿轴上的亮度剖面（L 中位，跨全部帧）', font=f_t, fill=(238, 238, 238))
d.text((L0, 52), '腿轴 u：0 = 髋，0.5 = 膝，1 = 踝。两人的护膝都是膝点两侧一段高亮平台：'
                 '张华白护膝 L≈170，郭深护膝 L≈165。', font=f_l, fill=(162, 162, 162))
d.text((L0, H - 26), '注：u<0.15 受短裤下摆影响，未参与判读；小腿末端（u>0.9）的回升是袜子/鞋。',
       font=f_s, fill=(116, 116, 116))

out = P.out('knee_profile.png')
img.save(out)
print('已写', out)
