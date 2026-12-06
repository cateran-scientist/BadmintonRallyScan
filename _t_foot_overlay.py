"""0:00.57~0:00.73 换号证据图（v2）：所有像素都标成「原片 1920×1080」口径。
图中面板 1/2 按 4 倍放大绘制，所以图上量到的长度 = 原片 px × 4。只出图，不改任何数据。"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = '.screenshots/foot_057_overlay.png'
BOX_A, BOX_B = [0.606, 0.510, 0.656, 0.690], [0.606, 0.511, 0.653, 0.686]
FOOT_A, FOOT_B = (400.6, 250.7), (399.2, 246.4)   # 640×360 坐标
GND_A, GND_B = (2.408, 8.243), (2.060, 9.009)
K = 3.0        # 640 口径 → 原片
S = 4          # 原片 → 图上

cap = cv2.VideoCapture('annot.mp4')
frames = {}
for i in (18, 19):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, fr = cap.read()
    if not ok:
        raise SystemExit('读帧失败')
    frames[i] = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
cap.release()

W = 900
FP = 'C:/Windows/Fonts/msyh.ttc'
FT = ImageFont.truetype(FP, 31)


def fit(s, maxw, size, path=FP):
    while size > 13 and ImageFont.truetype(path, size).getlength(s) > maxw:
        size -= 1
    return ImageFont.truetype(path, size)


def txt(d, xy, s, size=27, fill=(235, 235, 235), maxw=None):
    f = fit(s, maxw, size) if maxw else ImageFont.truetype(FP, size)
    d.text(xy, s, font=f, fill=fill)
    return f


# ---------- 面板 1：两帧叠加（4×） ----------
x0, y0, x1, y1 = 1120, 535, 1345, 800
A = frames[18].crop((x0, y0, x1, y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)
B = frames[19].crop((x0, y0, x1, y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.LANCZOS)
a = np.asarray(A).astype(np.float32)
b = np.asarray(B).astype(np.float32)
a[:, :, 1] *= 0.78
a[:, :, 2] *= 0.78
b[:, :, 0] *= 0.78
ov = Image.fromarray(np.clip(0.5 * a + 0.5 * b, 0, 255).astype(np.uint8))
d = ImageDraw.Draw(ov)
CW, CH = (x1 - x0) * S, (y1 - y0) * S


def p1(p):
    return ((p[0] * K - x0) * S, (p[1] * K - y0) * S)


def mark(p, col, lab, dx, dy, w=215):
    cx, cy = p1(p)
    d.ellipse([cx - 15, cy - 15, cx + 15, cy + 15], outline=col, width=4)
    d.line([(cx - 34, cy), (cx + 34, cy)], fill=col, width=3)
    d.line([(cx, cy - 34), (cx, cy + 34)], fill=col, width=3)
    d.line([(cx, cy), (cx + dx, cy + dy + 12)], fill=col, width=2)
    d.rectangle([cx + dx - 8, cy + dy - 4, cx + dx + w, cy + dy + 44], fill=(10, 10, 14))
    txt(d, (cx + dx, cy + dy), lab, 23, col)


# 鞋底/框底、脚点
mark(FOOT_A, (255, 90, 80), 'A 0:00.60', -250, 44)
mark(FOOT_B, (60, 220, 235), 'B 0:00.63', 46, -64)
cxa, cya = p1(FOOT_A)
cxb, cyb = p1(FOOT_B)
bx = cxa + 232
d.line([(bx, cya), (bx, cyb)], fill=(255, 235, 120), width=4)
for yy in (cya, cyb):
    d.line([(bx - 14, yy), (bx + 14, yy)], fill=(255, 235, 120), width=4)
ly = (cya + cyb) / 2
d.rectangle([bx + 16, ly - 40, bx + 258, ly + 40], fill=(10, 10, 14))
txt(d, (bx + 26, ly - 36), '12.9 px（原片）', 23, (255, 235, 120))
txt(d, (bx + 26, ly + 2), '= 4.3 px（640 口径）', 20, (205, 195, 155))

# 标尺：10 原片像素
sbx, sby = 26, CH - 52
d.rectangle([sbx - 8, sby - 34, sbx + 196, sby + 20], fill=(10, 10, 14))
d.line([(sbx, sby), (sbx + 10 * S, sby)], fill=(240, 240, 240), width=4)
for xx in (sbx, sbx + 10 * S):
    d.line([(xx, sby - 8), (xx, sby + 8)], fill=(240, 240, 240), width=4)
txt(d, (sbx, sby - 30), '10 原片 px（图内 40 px）', 19, (230, 230, 230))

# ---------- 面板 2：脚部放大（4×） ----------
zx0, zy0, zx1, zy1 = 1158, 700, 1262, 792
Z = Image.new('RGB', ((zx1 - zx0) * S * 2 + 24, (zy1 - zy0) * S + 104), (14, 14, 18))
dz = ImageDraw.Draw(Z)
for k, (fi, name) in enumerate(((18, '0:00.60  #4'), (19, '0:00.63  #5'))):
    img = frames[fi].crop((zx0, zy0, zx1, zy1)).resize(((zx1 - zx0) * S, (zy1 - zy0) * S), Image.LANCZOS)
    ox = k * ((zx1 - zx0) * S + 24)
    Z.paste(img, (ox, 104))
    txt(dz, (ox + 10, 12), name, 24, (250, 250, 250))
    for yv, col, lab in (((FOOT_A if k == 0 else FOOT_B)[1], (255, 90, 80), '脚点'),
                         ((BOX_A if k == 0 else BOX_B)[3] * 360, (255, 235, 120), '框底')):
        yy = 104 + (yv * K - zy0) * S
        dz.line([(ox, yy), (ox + (zx1 - zx0) * S, yy)], fill=col, width=3)
        lx = ox + 10 + (0 if lab == '脚点' else 175)
        dz.rectangle([lx, 56, lx + 15, 71], fill=col)
        txt(dz, (lx + 21, 50), '%s %.1f' % (lab, yv), 19, col)
txt(dz, (10, 82), '纵坐标 y 为 640×360 口径；原片 = y×3', 17, (150, 150, 155))

# ---------- 面板 3：球场俯视 ----------
GH = 400
court = Image.new('RGB', (W, GH), (17, 19, 23))
dc = ImageDraw.Draw(court)
gx0, gx1, gy0, gy1 = 0.4, 3.4, 7.4, 10.0


def cp(x, y):
    return (58 + (x - gx0) / 3.0 * (W - 120), GH - 44 - (y - gy0) / 2.6 * (GH - 88))


for gx in np.arange(gx0, gx1 + 1e-6, 0.5):
    dc.line([cp(gx, gy0), cp(gx, gy1)], fill=(35, 39, 46))
    txt(dc, (cp(gx, gy0)[0] - 10, GH - 36), '%.1f' % gx, 20, (100, 106, 116))
for gy in np.arange(gy0, gy1 + 1e-6, 0.5):
    dc.line([cp(gx0, gy), cp(gx1, gy)], fill=(35, 39, 46))
    txt(dc, (4, cp(gx0, gy)[1] - 12), '%.1f' % gy, 20, (100, 106, 116))
pa, pb = cp(*GND_A), cp(*GND_B)
dc.line([pa, pb], fill=(255, 235, 120), width=5)
dc.ellipse([pa[0] - 12, pa[1] - 12, pa[0] + 12, pa[1] + 12], fill=(255, 90, 80))
dc.ellipse([pb[0] - 12, pb[1] - 12, pb[0] + 12, pb[1] + 12], fill=(60, 220, 235))
txt(dc, (pa[0] + 18, pa[1] + 2), 'A (2.41, 8.24)', 20, (255, 120, 110))
txt(dc, (pb[0] + 18, pb[1] - 30), 'B (2.06, 9.01)', 20, (90, 230, 240))
txt(dc, ((pa[0] + pb[0]) / 2 + 20, (pa[1] + pb[1]) / 2 - 8), '0.84 m', 24, (255, 235, 120))
txt(dc, (58, 8), '球场俯视（米）：脚点位移 0.84 m ＝ 原片 13 px ＝ 图上 52 px', 20, (200, 200, 200))
sb = cp(gx1 - 1.0, gy0 + 0.12)
dc.line([sb, (sb[0] + (cp(gx1, gy0)[0] - cp(gx1 - 1, gy0)[0]), sb[1])], fill=(195, 195, 195), width=5)
txt(dc, (sb[0], sb[1] - 32), '1 m', 20, (195, 195, 195))

# ---------- 页眉 ----------
hdr = Image.new('RGB', (W, 210), (12, 12, 16))
dh = ImageDraw.Draw(hdr)
txt(dh, (10, 2), '同一个人，相隔 1 帧：0:00.60（红）→ 0:00.63（青）', 29, (245, 245, 245), W - 20)
txt(dh, (10, 43), '框底 248.4→247.0（640 坐标）＝原片 4.3 px：人几乎没动', 24, (200, 200, 200), W - 20)
txt(dh, (10, 77), '脚点 250.7→246.4（640 坐标）＝原片 12.9 px：差全在这一项', 24, (255, 150, 140), W - 20)
txt(dh, (10, 111), '该处 1 原片像素 = 0.064 m 地面 → 12.9 px = 0.84 m；硬门 0.45 m 只等于 7 px', 24, (255, 220, 120), W - 20)
txt(dh, (10, 145), '所以不是人走了 0.84 m，是脚点在 13 个像素里抖了一下', 24, (215, 215, 215), W - 20)
txt(dh, (10, 179), '面板 1/2 按 4× 放大：图上长度 = 原片 px × 4（12.9 → 52）', 19, (150, 150, 155), W - 20)

h1 = 210
h2 = h1 + CH
h3 = h2 + Z.size[1]
out = Image.new('RGB', (W, h3 + GH), (12, 12, 16))
out.paste(hdr, (0, 0))
out.paste(ov, (0, h1))
out.paste(Z, (0, h2))
out.paste(court, (0, h3))
out.save(OUT)
print('saved', OUT, out.size)
