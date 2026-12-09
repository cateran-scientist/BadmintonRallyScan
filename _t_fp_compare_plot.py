# -*- coding: utf-8 -*-
"""三口径的距离分布对比图（2026-12-10 03:0x）

每个口径一行：上排 258 个「同一个人、两条段」的距离，下排 115 个「不同人、时间重叠」的距离。
两排分得越开、阈值线落在空档里，说明这个口径越稳。
数据来自 `sig/fp_compare.npz`（`_t_parse_fp_eval.py` 产出）。
"""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

import _t_paths as P

F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_t = ImageFont.truetype(FB, 21)
f_h = ImageFont.truetype(FB, 16)
f_l = ImageFont.truetype(F, 14)
f_s = ImageFont.truetype(F, 13)

z = np.load(P.cache('ylp640_256', 'fp_compare') if False else P.out('fp_compare.npz'), allow_pickle=True)
TAGS = [str(x) for x in z['tags']]
TH = z['th']; EER = z['eer']
A = {t: z['A%d' % i] for i, t in enumerate(TAGS)}
B = {t: z['B%d' % i] for i, t in enumerate(TAGS)}
THD = {t: TH[i] for i, t in enumerate(TAGS)}
EERD = {t: EER[i] for i, t in enumerate(TAGS)}

PICK = ['G34 全 34 段', 'G34 去臂去头 20 段', 'G28 细分 28 段', 'P8  上衣4带+裤4带', 'G28 +P2']
TITLE = ['① 现行：34 段全用（含手臂、头）', '② 去手臂、去头：20 段', '③ 躯干 8 段 + 腿脚 4 段（28 段）',
         '④ 只要解析：上衣 4 带 + 裤 4 带', '⑤ ③ + 解析（上衣整类、裤整类）']
PICK = [p for p in PICK if p in A]
TITLE = TITLE[:len(PICK)]

CANW = 1280
PH = 150
TOP = 92
CANH = TOP + PH * len(PICK) + 56
X0, X1 = 300, 1030
DMAX = 32.0

canvas = np.full((CANH, CANW, 3), 17, np.uint8)


def xmap(d):
    return int(X0 + (min(max(d, 0.0), DMAX) / DMAX) * (X1 - X0))


# 竖参考线
for gv in range(0, 33, 4):
    x = xmap(gv)
    cv2.line(canvas, (x, TOP - 12), (x, CANH - 46), (34, 34, 34), 1)

TXT = []
for i, (tg, ti) in enumerate(zip(PICK, TITLE)):
    y0 = TOP + i * PH
    a, b = A[tg], B[tg]
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    TXT.append((16, y0 + 6, ti, f_h, (226, 226, 226)))
    TXT.append((16, y0 + 30, '同人 %d 对 / 异人 %d 对' % (len(a), len(b)), f_s, (140, 140, 140)))
    margin = float(b.min() - a.max())
    TXT.append((16, y0 + 48, 'EER %.2f%%   余量 %+.2f' % (EERD[tg], margin), f_s,
                (120, 220, 150) if margin > 0 else (110, 120, 240)))
    # 同人一排
    ya = y0 + 78
    yb = y0 + 112
    TXT.append((X0 - 66, ya - 9, '同人', f_s, (150, 190, 250)))
    TXT.append((X0 - 66, yb - 9, '异人', f_s, (240, 200, 130)))
    rng = np.random.default_rng(7 + i)
    for d in a:
        cv2.circle(canvas, (xmap(float(d)), int(ya + rng.integers(-7, 8))), 2, (230, 160, 90), -1, cv2.LINE_AA)
    for d in b:
        cv2.circle(canvas, (xmap(float(d)), int(yb + rng.integers(-7, 8))), 2, (90, 200, 235), -1, cv2.LINE_AA)
    xt = xmap(float(THD[tg]))
    for yy in range(ya - 16, yb + 18, 8):
        cv2.line(canvas, (xt, yy), (xt, min(yy + 4, yb + 18)), (200, 220, 255), 1)
    TXT.append((xt + 4, ya - 26, '阈 %.2f' % THD[tg], f_s, (200, 220, 255)))

# 图例与说明
img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
d = ImageDraw.Draw(img)
d.text((16, 8), '五种口径：同人距离（上排）与异人距离（下排）分不分得开', font=f_t, fill=(238, 238, 238))
d.text((16, 38), '每个点 = 一对段。横轴 = 白化欧氏距离（无量纲）；竖虚线 = 该口径下的最优阈值；'
                 '两排之间的空档就是「余量」，余量为正说明一条阈值能全分对。', font=f_l, fill=(150, 150, 150))
for (x, y, t, fo, c) in TXT:
    d.text((x, y), t, font=fo, fill=c)
for gv in range(0, 33, 4):
    d.text((xmap(gv) - 8, CANH - 40), str(gv), font=f_s, fill=(130, 130, 130))
d.text((X0, CANH - 20), '白化欧氏距离（σ 只用「两折都不涉及」的同人对拟合）', font=f_l, fill=(130, 130, 130))

out = P.out('fp_compare.png')
img.save(out)
print('已写', out.name)
for i, tg in enumerate(PICK):
    a = A[tg][np.isfinite(A[tg])]; b = B[tg][np.isfinite(B[tg])]
    print('  %-24s EER %5.2f%%  余量 %+6.2f  同人 p95 %.2f  异人 p5 %.2f'
          % (tg, EERD[tg], b.min() - a.max(), np.percentile(a, 95), np.percentile(b, 5)))
