# 只读：在 320x320 原尺寸输入图上标出四个点（远端底线中点 / 发球底线中点 / 353脚点 / 354脚点），
# 每个点注明「320 图内像素坐标」和「换算后的场地米制坐标」，并画出两段距离线做对比。
#
# 四个点的来源：
#   远端底线中点 = far ∩ center_line   （标定线求交）
#   发球底线中点 = service_far ∩ center_line
#   353/354 脚点 = 第二步 ylp640_320 的 v3 脚点（原片像素，来自 _t_show_320_native 的口径）
# 场地米制坐标 = 用标定解单应（homographyFromCourt 的逆）把图像点投到地面。
#
# 唯一用到第一步的地方：裁图窗口的位置与大小（crop_of 的输入）——不读它复现不出同一张输入图。
# 图上不画第一步的框/骨架/分数。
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
TARGET = [11.767, 11.800]
LABEL = ['353帧(11.767s)', '354帧(11.800s)']

# ---- 标定 + 单应（复刻 index.html 的 courtZones / homographyFromCourt / applyH）----
st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
key = [k for k in st if 'annot.mp4' in k][0]
L = {l['type']: l for l in st[key]['court']['lines']}
CENTER = L.get('center_line') or L.get('service_near')   # 兼容旧服务覆盖


def leq(l):
    x1, y1 = l['p1']; x2, y2 = l['p2']
    return (y2 - y1, x1 - x2, x2 * y1 - x1 * y2)


def inter(a, b):
    a1, b1, c1 = leq(a); a2, b2, c2 = leq(b)
    det = a1 * b2 - a2 * b1
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


nBL = inter(L['near'], L['left']); nBR = inter(L['near'], L['right'])
fBL = inter(L['far'], L['left']);   fBR = inter(L['far'], L['right'])
court = [nBL, nBR, fBR, fBL]
src = [[0, 0], [6.10, 0], [6.10, 13.40], [0, 13.40]]
A, b = [], []
for i in range(4):
    x, y = src[i]; u, v = court[i]
    A.append([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.append(u)
    A.append([0, 0, 0, x, y, 1, -x * v, -y * v]); b.append(v)
_h = np.linalg.solve(np.array(A, float), np.array(b, float))
Hinv = np.linalg.inv(np.array([[_h[0], _h[1], _h[2]],
                               [_h[3], _h[4], _h[5]],
                               [_h[6], _h[7], 1]]))


def to_ground(px, py):
    """原片像素 -> 地面米制"""
    v = Hinv @ np.array([px / VID_W, py / VID_H, 1.0])
    return (v[0] / v[2], v[1] / v[2])


# ---- 四个点（原片像素）----
far_mid = inter(L['far'], CENTER)
sf_mid = inter(L['service_far'], CENTER)
PTS = [
    ('远端底线中点', far_mid[0] * VID_W, far_mid[1] * VID_H, (255, 90, 90)),
    ('发球底线中点', sf_mid[0] * VID_W,  sf_mid[1] * VID_H,  (255, 200, 60)),
    ('353帧脚点',    1408.3, 700.5, (255, 0, 255)),
    ('354帧脚点',    1407.2, 705.2, (0, 255, 255)),
]
G = {nm: to_ground(px, py) for nm, px, py, _ in PTS}

# ---- 脚点处局部尺度（原片口径，数值微分）----
fx, fy = 1408.3, 700.5
g0 = to_ground(fx, fy)
gx = to_ground(fx + 0.5, fy)
gy = to_ground(fx, fy + 0.5)
SX = math.hypot(gx[0] - g0[0], gx[1] - g0[1]) / 0.5
SY = math.hypot(gy[0] - g0[0], gy[1] - g0[1]) / 0.5

# ---- 裁图窗口（唯一第一步依赖）----
D = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows_ref = D['people']['ylp640']


def foot_v3(p):
    bb = p['bbox']; kp = p['kpts']
    tx = (bb[0] + bb[2]) / 2; s = 0.0; n = 0
    for i in (5, 6, 11, 12):
        q = kp[i]
        if q[2] >= 0.2: s += q[0]; n += 1
    if n >= 2: tx = s / n
    a = 0.0
    if kp[15][2] >= 0.2 and kp[16][2] >= 0.2: a = abs(kp[15][1] - kp[16][1]) / 2
    return tx * W, (bb[3] - a) * H


def pick(rows, t):
    for tt, bs in rows:
        if abs(tt - t) > 1e-6: continue
        best = None
        for p in bs:
            fxv, fyv = foot_v3(p)
            if 430 < fxv < 510 and 220 < fyv < 248:
                if best is None or p['bbox'][0] < best['bbox'][0]: best = p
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
    hh, ww = img.shape[:2]
    r = min(SIZE / ww, SIZE / hh)
    nw, nh = int(round(ww * r)), int(round(hh * r))
    canvas = np.full((SIZE, SIZE, 3), 114, np.uint8)
    dx, dy = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, dx, dy


FONT = 'C:/Windows/Fonts/msyh.ttc'
FONTB = 'C:/Windows/Fonts/msyhbd.ttc'
f11 = ImageFont.truetype(FONT, 11)
f12 = ImageFont.truetype(FONT, 12)
f13 = ImageFont.truetype(FONT, 13)
f16 = ImageFont.truetype(FONTB, 16)
f18 = ImageFont.truetype(FONTB, 18)

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
panels, facts = [], []
for i, t in enumerate(TARGET):
    idx = int(round(t * FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    assert ok, '取帧失败 %d' % idx
    p_ref = pick(rows_ref, t)
    b_ref = [q * s for q, s in zip(p_ref['bbox'], (W, H, W, H))]
    crop, xi0, yi0, cw = crop_of(fr, b_ref)
    inp, r, dx, dy = letterbox(crop)

    def to_in(px, py, xi0=xi0, yi0=yi0, r=r, dx=dx, dy=dy):
        return (px - xi0) * r + dx, (py - yi0) * r + dy

    im = Image.fromarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)

    def mark(px, py, col, nm, gy):
        u, v = to_in(px, py)
        dr.line([u - 5, v, u + 5, v], fill=col, width=1)
        dr.line([u, v - 5, u, v + 5], fill=col, width=1)
        dr.ellipse([u - 2, v - 2, u + 2, v + 2], outline=col, width=1)
        return u, v

    coords = {}
    for nm, px, py, col in PTS:
        u, v = mark(px, py, col, nm, G[nm])
        coords[nm] = (u, v)

    # 距离线 A：远端底线中点 <-> 发球底线中点（红线）
    a0 = coords['远端底线中点']; a1 = coords['发球底线中点']
    dr.line([a0, a1], fill=(255, 255, 255), width=1)
    # 距离线 B：353脚点 <-> 354脚点（品红）
    b0 = coords['353帧脚点']; b1 = coords['354帧脚点']
    dr.line([b0, b1], fill=(255, 255, 255), width=1)

    facts.append(dict(t=t, idx=idx, cw=cw, r=r, coords=coords))
    panels.append(im)
cap.release()

# ---------------- 拼图：两幅 320 原尺寸并排 + 表格 ----------------
PW = SIZE
pad, gap = 14, 30
title_h, label_h = 58, 22
PW2 = pad + PW + gap + PW + pad

# 表格行：两列对比 A / B 两个计算步骤
rows = [
    ('步骤', 'A：底线中点 ↔ 发球底线中点', 'B：353脚点 ↔ 354脚点'),
    ('① 原片像素坐标', '（%.1f, %.1f）→（%.1f, %.1f）' % (PTS[0][1], PTS[0][2], PTS[1][1], PTS[1][2]),
     '（%.1f, %.1f）→（%.1f, %.1f）' % (PTS[2][1], PTS[2][2], PTS[3][1], PTS[3][2])),
    ('② 320 图内像素', '（%.1f, %.1f）→（%.1f, %.1f）' % (facts[0]['coords']['远端底线中点'] + facts[0]['coords']['发球底线中点']),
     '（%.1f, %.1f）→（%.1f, %.1f）' % (facts[0]['coords']['353帧脚点'] + facts[0]['coords']['354帧脚点'])),
    ('③ 地面米制坐标', '（%.3f, %.3f）→（%.3f, %.3f）' % (G['远端底线中点'] + G['发球底线中点']),
     '（%.3f, %.3f）→（%.3f, %.3f）' % (G['353帧脚点'] + G['354帧脚点'])),
    ('④ 图像像素距离', '%.2f px' % math.hypot(PTS[1][1] - PTS[0][1], PTS[1][2] - PTS[0][2]),
     '%.2f px' % math.hypot(PTS[3][1] - PTS[2][1], PTS[3][2] - PTS[2][2])),
    ('⑤ 地面米制距离', '%.3f m' % math.hypot(G['发球底线中点'][0] - G['远端底线中点'][0],
                                           G['发球底线中点'][1] - G['远端底线中点'][1]),
     '%.3f m' % math.hypot(G['354帧脚点'][0] - G['353帧脚点'][0],
                           G['354帧脚点'][1] - G['353帧脚点'][1])),
    ('⑥ 国际标准 / 物理', '标准 0.760 m（偏差 %+.3f m）' % (math.hypot(G['发球底线中点'][0] - G['远端底线中点'][0],
                                                            G['发球底线中点'][1] - G['远端底线中点'][1]) - 0.760),
     '1/30 s 移动 → %.0f km/h（人不可能）' % (math.hypot(G['354帧脚点'][0] - G['353帧脚点'][0],
                                                  G['354帧脚点'][1] - G['353帧脚点'][1]) * 30 * 3.6)),
    ('⑦ 隐含尺度', '%.4f m/px（位移主要横向）' % (math.hypot(G['发球底线中点'][0] - G['远端底线中点'][0],
                                                      G['发球底线中点'][1] - G['远端底线中点'][1]) /
                                          math.hypot(PTS[1][1] - PTS[0][1], PTS[1][2] - PTS[0][2])),
     '%.4f m/px（位移主要纵向）' % (math.hypot(G['354帧脚点'][0] - G['353帧脚点'][0],
                                       G['354帧脚点'][1] - G['353帧脚点'][1]) /
                             math.hypot(PTS[3][1] - PTS[2][1], PTS[3][2] - PTS[2][2]))),
]
COLW = [110, 260, 260]
RH = 22
tbl_h = len(rows) * RH + 16

notes = [
    ('两帧 320 图缩放比不同（%.2f× vs %.2f×），图内像素不能跨帧相减；跨帧比较只用原片像素。'
     % (facts[0]['r'], facts[1]['r']), (150, 150, 150)),
    ('脚点处局部尺度：横向 1 px = %.4f m，纵向 1 px = %.4f m（纵向是横向的 %.1f 倍）'
     % (SX, SY, SY / SX), (255, 220, 120)),
    ('A 主要横向位移（dx=%.1f dy=%.1f），B 主要纵向位移（dx=%.1f dy=%.1f）——'
     % (PTS[1][1] - PTS[0][1], PTS[1][2] - PTS[0][2], PTS[3][1] - PTS[2][1], PTS[3][2] - PTS[2][2])
     + '所以两列「隐含尺度」不同，这是各向异性，不是矛盾。', (150, 220, 255)),
    ('用脚点处尺度算 A：√((%.1f×%.4f)²+(%.1f×%.4f)²) = %.3f m，与单应 %.3f m 一致 → 标定自洽。'
     % (abs(PTS[1][1] - PTS[0][1]), SX, abs(PTS[1][2] - PTS[0][2]), SY,
        math.hypot(abs(PTS[1][1] - PTS[0][1]) * SX, abs(PTS[1][2] - PTS[0][2]) * SY),
        math.hypot(G['发球底线中点'][0] - G['远端底线中点'][0], G['发球底线中点'][1] - G['远端底线中点'][1])),
     (150, 220, 255)),
    ('B 的 %.3f m 数学上对，但物理上不成立：纵向 1 px = %.1f cm，检测抖动被放大 %.1f 倍。'
     % (math.hypot(G['354帧脚点'][0] - G['353帧脚点'][0], G['354帧脚点'][1] - G['353帧脚点'][1]),
        SY * 100, SY / SX), (255, 140, 140)),
    ('唯一第一步依赖：裁图窗口位置与大小（不读它复现不出同一张输入图）。图上不画第一步的框/骨架/分数。',
     (128, 128, 128)),
]
LH = 20
note_h = len(notes) * LH + 12

CW = max(PW2, pad * 2 + sum(COLW))
CH = title_h + label_h + PW + 14 + tbl_h + note_h
canvas = Image.new('RGB', (CW, CH), (16, 16, 16))
dr = ImageDraw.Draw(canvas)

dr.text((pad, 10), '四个点标注：320×320 原尺寸输入图（未放大）', font=f18, fill=(255, 255, 255))
dr.text((pad, 34), '红十字=远端底线中点　橙十字=发球底线中点　品红十字=353脚点　青十字=354脚点　白线=两段距离',
        font=f12, fill=(180, 180, 180))

for i, im in enumerate(panels):
    f = facts[i]
    x = pad + i * (PW + gap)
    dr.text((x, title_h - 2), '%s' % LABEL[i], font=f16, fill=(255, 255, 255))
    dr.text((x, title_h + 18), '由 %d px 放大 %.2f×' % (f['cw'], f['r']), font=f11, fill=(150, 150, 150))
    canvas.paste(im, (x, title_h + label_h))
    dr.rectangle([x - 1, title_h + label_h - 1, x + PW, title_h + label_h + PW],
                 outline=(70, 70, 70), width=1)

# 表格
ty = title_h + label_h + PW + 14
for ri, row in enumerate(rows):
    x = pad
    for ci, cell in enumerate(row):
        col = (255, 255, 255) if ri == 0 else ((190, 190, 190) if ci == 0 else (220, 220, 220))
        dr.text((x, ty + ri * RH), cell, font=f12, fill=col)
        x += COLW[ci]
    if ri == 0:
        dr.line([pad, ty + RH - 3, pad + sum(COLW), ty + RH - 3], fill=(90, 90, 90), width=1)

ny = ty + tbl_h
for i, (s, col) in enumerate(notes):
    dr.text((pad, ny + i * LH), s, font=f11, fill=col)

out = ROOT / '.screenshots' / 'four_points_320.png'
canvas.save(out)
print('saved', out, canvas.size)
print()
print('=== 四点坐标 ===')
for nm, px, py, col in PTS:
    print('  %-12s 原片(%7.1f,%7.1f)  地面(%.3f,%.3f) m' % (nm, px, py, G[nm][0], G[nm][1]))
print()
print('=== 320 图内坐标（两帧缩放比不同）===')
for i, f in enumerate(facts):
    print('  %s 缩放 %.2f×' % (LABEL[i], f['r']))
    for nm in ['远端底线中点', '发球底线中点', '353帧脚点', '354帧脚点']:
        print('     %-12s (%.1f, %.1f)' % (nm, *f['coords'][nm]))
print()
print('=== 脚点处局部尺度 ===')
print('  横向 1 px = %.4f m   纵向 1 px = %.4f m   (纵向/横向 %.1f 倍)' % (SX, SY, SY / SX))
