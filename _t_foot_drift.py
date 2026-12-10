# 只读：溯源 353->354 脚点 4.7 原片像素漂移来自哪个数据点。
# 只画 353 帧的 320x320 原尺寸输入图，把 353(之前) 与 354(之后) 两套骨架/框/脚点叠在同一张图上。
#
# 关键口径：两帧裁图窗口不同(缩比 1.74 vs 1.60)，图内像素不能跨帧相减。
# 所以 354 的坐标一律先换回「原片像素」，再用 **353 的窗口参数** 投到 353 的图上。
#
# 唯一用到第一步(ylp640)的地方：裁图窗口的位置与大小（不读它复现不出同一张输入图）。
import json
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

ROOT = Path('P:/tracknet')
W, H = 640, 360
VID_W, VID_H = 1920, 1080
CROP_EXPAND = 1.25
SIZE = 320
FPS = 30
T0, T1 = 11.767, 11.800

D = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows_ref = D['people']['ylp640']        # 仅为裁图窗口
rows_out = D['people']['ylp640_320']    # 图上一切

FONT = 'C:/Windows/Fonts/msyh.ttc'
FONTB = 'C:/Windows/Fonts/msyhbd.ttc'
f11 = ImageFont.truetype(FONT, 11)
f12 = ImageFont.truetype(FONT, 12)
f13 = ImageFont.truetype(FONT, 13)
f14 = ImageFont.truetype(FONT, 14)
f16 = ImageFont.truetype(FONTB, 16)
f18 = ImageFont.truetype(FONTB, 18)

PAIRS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
         (0, 5), (0, 6)]
NAMES = {0: '鼻', 1: '左眼', 2: '右眼', 3: '左耳', 4: '右耳', 5: '左肩', 6: '右肩',
         7: '左肘', 8: '右肘', 9: '左腕', 10: '右腕', 11: '左髋', 12: '右髋',
         13: '左膝', 14: '右膝', 15: '左踝', 16: '右踝'}

C_BEFORE = (0, 225, 255)     # 353 之前：青
C_AFTER = (255, 140, 0)      # 354 之后：橙
C_BOX_B = (0, 255, 90)       # 353 框：绿
C_BOX_A = (255, 60, 200)     # 354 框：品红
C_FOOT_B = (0, 255, 255)
C_FOOT_A = (255, 90, 0)
C_HOT = (255, 40, 40)        # 抖动源：红


def foot_v3(p):
    """v3 脚点（任务书 §27）：(躯干x, 框底y − 半踝高差)。返回 640 口径像素 + a。"""
    b = p['bbox']
    kp = p['kpts']
    tx = (b[0] + b[2]) / 2
    s, n = 0.0, 0
    for i in (5, 6, 11, 12):
        q = kp[i]
        if q[2] >= 0.2:
            s += q[0]; n += 1
    if n >= 2:
        tx = s / n
    a = 0.0
    if kp[15][2] >= 0.2 and kp[16][2] >= 0.2:
        a = abs(kp[15][1] - kp[16][1]) / 2
    return tx * W, (b[3] - a) * H, a


def pick(rows, t):
    for tt, bs in rows:
        if abs(tt - t) > 1e-6:
            continue
        best = None
        for p in bs:
            fx, fy, _ = foot_v3(p)
            if 430 < fx < 510 and 220 < fy < 248:
                if best is None or p['bbox'][0] < best['bbox'][0]:
                    best = p
        return best
    return None


def crop_of(fr, b):
    x0, y0, x1, y1 = b
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * CROP_EXPAND
    sx, sy = VID_W / W, VID_H / H
    X, Y, S = cx * sx, cy * sy, side * sx
    xi0 = int(max(0, X - S / 2)); yi0 = int(max(0, Y - S / 2))
    xi1 = int(min(VID_W, X + S / 2)); yi1 = int(min(VID_H, Y + S / 2))
    return fr[yi0:yi1, xi0:xi1], xi0, yi0, (xi1 - xi0)


def letterbox(img):
    h, w = img.shape[:2]
    r = min(SIZE / w, SIZE / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    dx, dy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, dx, dy


# ---------------- 取 353 帧的输入图 ----------------
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
idx = int(round(T0 * FPS))
cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
ok, fr = cap.read()
assert ok
cap.release()

p_ref = pick(rows_ref, T0)
p0 = pick(rows_out, T0)   # 353 之前
p1 = pick(rows_out, T1)   # 354 之后
assert p_ref and p0 and p1

b_ref = [q * s for q, s in zip(p_ref['bbox'], (W, H, W, H))]
crop, xi0, yi0, cw = crop_of(fr, b_ref)
inp, r, dx, dy = letterbox(crop)


def to_in(nx, ny):
    """归一化 -> 原片像素 -> 353 帧 320 图内像素（354 的点也走这条，统一用原片像素中介）。"""
    return (nx * VID_W - xi0) * r + dx, (ny * VID_H - yi0) * r + dy


im = Image.fromarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
dr = ImageDraw.Draw(im)

# ---------------- 画两套框 ----------------
for p, col in ((p1, C_BOX_A), (p0, C_BOX_B)):
    m0, n0 = to_in(p['bbox'][0], p['bbox'][1])
    m1, n1 = to_in(p['bbox'][2], p['bbox'][3])
    dr.rectangle([m0, n0, m1, n1], outline=col, width=1)

# ---------------- 画两套骨架 ----------------
pts0 = [to_in(p0['kpts'][i][0], p0['kpts'][i][1]) for i in range(17)]
pts1 = [to_in(p1['kpts'][i][0], p1['kpts'][i][1]) for i in range(17)]
for a, b in PAIRS:
    if p1['kpts'][a][2] >= 0.2 and p1['kpts'][b][2] >= 0.2:
        dr.line([pts1[a], pts1[b]], fill=C_AFTER, width=1)
for a, b in PAIRS:
    if p0['kpts'][a][2] >= 0.2 and p0['kpts'][b][2] >= 0.2:
        dr.line([pts0[a], pts0[b]], fill=C_BEFORE, width=1)

# ---------------- 关键点 + 抖动箭头 ----------------
HOT = (14, 16)   # 右膝、右踝 = 抖动源
for i in range(17):
    if p0['kpts'][i][2] < 0.2 or p1['kpts'][i][2] < 0.2:
        continue
    u0, v0 = pts0[i]
    u1, v1 = pts1[i]
    hot = i in HOT
    rr = 3 if hot else (2 if i in (5, 6, 11, 12, 13, 15) else 1)
    col = C_HOT if hot else C_BEFORE
    dr.ellipse([u0 - rr, v0 - rr, u0 + rr, v0 + rr], fill=col)
    dr.ellipse([u1 - rr, v1 - rr, u1 + rr, v1 + rr], fill=C_HOT if hot else C_AFTER)
    if hot:
        dr.line([u0, v0, u1, v1], fill=C_HOT, width=2)

# ---------------- 脚点 ----------------
f0 = foot_v3(p0); f1 = foot_v3(p1)
fu0, fv0 = to_in(f0[0] / W, f0[1] / H)
fu1, fv1 = to_in(f1[0] / W, f1[1] / H)
for (u, v), col in (((fu1, fv1), C_FOOT_A), ((fu0, fv0), C_FOOT_B)):
    dr.line([u - 5, v, u + 5, v], fill=col, width=1)
    dr.line([u, v - 5, u, v + 5], fill=col, width=1)
dr.line([fu0, fv0, fu1, fv1], fill=(255, 255, 255), width=1)

# ---------------- 框底抖动标线（右侧引出）----------------
by0 = to_in(0, p0['bbox'][3])[1]
by1 = to_in(0, p1['bbox'][3])[1]
bx = to_in(p0['bbox'][2], 0)[0]
dr.line([bx - 40, by0, bx + 6, by0], fill=C_BOX_B, width=1)
dr.line([bx - 40, by1, bx + 6, by1], fill=C_BOX_A, width=1)

# ---------------- 文字标注（直接写在图上）----------------
def tag(xy, s, col, font=f11):
    dr.text(xy, s, font=font, fill=col)

tag((fu0 - 58, fv0 - 13), '脚点 353', C_FOOT_B)
tag((fu1 + 8, fv1 + 2), '脚点 354', C_FOOT_A)
tag((pts0[16][0] - 66, pts0[16][1] - 5), '右踝 353', C_BEFORE)
tag((pts1[16][0] + 8, pts1[16][1] - 5), '右踝 354 抖5.4', C_HOT)
tag((pts0[14][0] - 66, pts0[14][1] - 5), '右膝 353', C_BEFORE)
tag((pts1[14][0] + 8, pts1[14][1] - 5), '右膝 354 抖6.8', C_HOT)
tag((pts0[15][0] + 6, pts0[15][1] - 6), '左踝', C_BEFORE)
tag((bx - 78, by0 - 13), '框底 353', C_BOX_B)
tag((bx - 96, by1 + 1), '框底 354 抖2.8', C_BOX_A)

# ---------------- 数值 ----------------
k0, k1 = p0['kpts'], p1['kpts']
b0, b1 = p0['bbox'], p1['bbox']
by0o, by1o = b0[3] * VID_H, b1[3] * VID_H
a0o = abs(k0[15][1] - k0[16][1]) / 2 * VID_H
a1o = abs(k1[15][1] - k1[16][1]) / 2 * VID_H
fy0o, fy1o = by0o - a0o, by1o - a1o
dfoot = fy1o - fy0o
dbox = by1o - by0o
da = a1o - a0o

# ---------------- 拼图 ----------------
PW = SIZE
pad = 14
title_h, label_h = 58, 40
lines = [
    ('脚点 v3 = (躯干x, 框底y − 半踝高差a)，y 方向只有两个来源。4.70 px 全部拆开：', (230, 230, 230)),
    ('① 框底 bbox[3]：%.2f → %.2f，抖 %+.2f px  →  贡献 %+.2f px（占 %.0f%%）'
     % (by0o, by1o, dbox, dbox, dbox / dfoot * 100), (255, 120, 220)),
    ('② 半踝高差 a = |左踝y − 右踝y|/2：%.2f → %.2f，变化 %+.2f px  →  脚点减 a，贡献 %+.2f px（占 %.0f%%）'
     % (a0o, a1o, da, -da, -da / dfoot * 100), (255, 150, 60)),
    ('　　a 变小的原因：右踝 y %.2f → %.2f 抖 %+.2f px（★元凶），左踝只抖 %+.2f px'
     % (k0[16][1] * VID_H, k1[16][1] * VID_H, (k1[16][1] - k0[16][1]) * VID_H,
        (k1[15][1] - k0[15][1]) * VID_H), (255, 90, 90)),
    ('合计：脚点 y %.2f → %.2f，漂移 %+.2f px（原片口径）' % (fy0o, fy1o, dfoot), (255, 255, 255)),
    ('', (0, 0, 0)),
    ('为什么不是人动了：躯干（两髋）只抖 %.2f / %.2f px，框宽 %.3f → %.3f px 完全没变。'
     % (math.hypot((k1[11][0] - k0[11][0]) * VID_W, (k1[11][1] - k0[11][1]) * VID_H),
        math.hypot((k1[12][0] - k0[12][0]) * VID_W, (k1[12][1] - k0[12][1]) * VID_H),
        (b0[2] - b0[0]) * VID_W, (b1[2] - b1[0]) * VID_W), (150, 220, 255)),
    ('抖的是右腿这一整条链：右膝 %+.2f、右踝 %+.2f px（纵向），左腿膝 %+.2f、踝 %+.2f px。'
     % ((k1[14][1] - k0[14][1]) * VID_H, (k1[16][1] - k0[16][1]) * VID_H,
        (k1[13][1] - k0[13][1]) * VID_H, (k1[15][1] - k0[15][1]) * VID_H), (150, 220, 255)),
    ('框底 %.2f 比两踝最低点还低 %.2f px —— 框底是模型外推的边界，不跟随踝，所以它自己抖 %.2f px。'
     % (by1o, by1o - max(k1[15][1], k1[16][1]) * VID_H, dbox), (255, 220, 120)),
    ('', (0, 0, 0)),
    ('口径：两帧裁图窗口不同（缩比 1.74× vs 1.60×），图内像素不能跨帧相减。'
     '354 的点一律先换回原片像素，再用 353 的窗口参数投到本图。', (140, 140, 140)),
    ('唯一用到第一步(ylp640)的地方：裁图窗口的位置与大小。本图其余全部来自第二步 ylp640_320。', (140, 140, 140)),
]
LH = 20
foot_h = len(lines) * LH + 16
need = max(int(f12.getlength(s)) for s, _ in lines if s)
CW = max(pad * 2 + PW + 400, need + pad * 2)
CH = title_h + label_h + PW + foot_h

canvas = Image.new('RGB', (CW, CH), (16, 16, 16))
cd = ImageDraw.Draw(canvas)
cd.text((pad, 8), '353 帧：之前(青) vs 之后(橙) 骨架叠加 —— 溯源脚点 4.7 px 漂移', font=f18, fill=(255, 255, 255))
cd.text((pad, 34), '青 = 353 帧(之前)　橙 = 354 帧(之后)　红 = 抖动源(右膝/右踝)　绿框 = 353　品红框 = 354',
        font=f12, fill=(180, 180, 180))

X0 = pad
Y0 = title_h + label_h
canvas.paste(im, (X0, Y0))
cd.rectangle([X0 - 1, Y0 - 1, X0 + PW, Y0 + PW], outline=(70, 70, 70), width=1)

# 右侧：分解条形图
BX = X0 + PW + 26
cd.text((BX, Y0 - 2), '脚点 y 漂移 %.2f px 的来源分解' % dfoot, font=f14, fill=(255, 255, 255))
BAR = 300
tot = dfoot
items = [('① 框底 bbox[3]', dbox, (255, 120, 220)),
         ('② 踝高差 a（右踝抖）', -da, (255, 150, 60))]
yy = Y0 + 24
for nm, v, col in items:
    cd.text((BX, yy), nm, font=f12, fill=col)
    cd.text((BX, yy + 15), '%+.2f px（%.0f%%）' % (v, v / tot * 100), font=f13, fill=col)
    w = int(abs(v) / tot * BAR)
    cd.rectangle([BX, yy + 34, BX + w, yy + 43], fill=col)
    yy += 56
cd.text((BX, yy), '合计 %+.2f px' % tot, font=f13, fill=(255, 255, 255))

# 右侧：抖动排行
yy += 30
cd.text((BX, yy), '17 关键点抖动排行（原片 px）', font=f14, fill=(255, 255, 255))
yy += 22
recs = []
for i in range(17):
    if p0['kpts'][i][2] < 0.2 or p1['kpts'][i][2] < 0.2:
        continue
    ddx = (k1[i][0] - k0[i][0]) * VID_W
    ddy = (k1[i][1] - k0[i][1]) * VID_H
    recs.append((math.hypot(ddx, ddy), i, ddx, ddy))
for d, i, ddx, ddy in sorted(recs, reverse=True)[:5]:
    col = C_HOT if i in HOT else (200, 200, 200)
    cd.text((BX, yy), '%-4s %5.2f px  (dx %+.2f  dy %+.2f)' % (NAMES[i], d, ddx, ddy),
            font=f12, fill=col)
    yy += 18
cd.text((BX, yy + 4), '★ 右膝/右踝 = 抖动源', font=f12, fill=C_HOT)

y = Y0 + PW + 12
for i, (s, col) in enumerate(lines):
    if s:
        cd.text((pad, y + i * LH), s, font=f12, fill=col)

out = ROOT / '.screenshots' / 'foot_drift_353.png'
canvas.save(out)
print('saved', out, canvas.size)
print()
print('=== 脚点 y 漂移分解 ===')
print('  框底 bbox[3] : %.3f -> %.3f  Δ=%+.3f px  贡献 %+.3f (%.1f%%)' % (by0o, by1o, dbox, dbox, dbox / dfoot * 100))
print('  半踝高差 a   : %.3f -> %.3f  Δ=%+.3f px  贡献 %+.3f (%.1f%%)' % (a0o, a1o, da, -da, -da / dfoot * 100))
print('  合计脚点 y   : %.3f -> %.3f  Δ=%+.3f px' % (fy0o, fy1o, dfoot))
print()
print('  右踝 y: %.2f -> %.2f  Δ=%+.2f px  ★' % (k0[16][1] * VID_H, k1[16][1] * VID_H, (k1[16][1] - k0[16][1]) * VID_H))
print('  左踝 y: %.2f -> %.2f  Δ=%+.2f px' % (k0[15][1] * VID_H, k1[15][1] * VID_H, (k1[15][1] - k0[15][1]) * VID_H))
print('  右膝 y: %.2f -> %.2f  Δ=%+.2f px' % (k0[14][1] * VID_H, k1[14][1] * VID_H, (k1[14][1] - k0[14][1]) * VID_H))
print('  框底  : %.2f -> %.2f  Δ=%+.2f px' % (by0o, by1o, dbox))
print('  框宽  : %.3f -> %.3f  Δ=%+.3f px' % ((b0[2] - b0[0]) * VID_W, (b1[2] - b1[0]) * VID_W, ((b1[2] - b1[0]) - (b0[2] - b0[0])) * VID_W))
