# 只读：把 11.767s / 11.800s 两帧喂给精修模型(YLP320)的 320x320 输入图截出来，**按原尺寸显示，不放大**。
# 图上只画精修模型自己返回的东西：绿框(bbox) + 17 个关键点 + 骨架 + v3 脚点。
# 不画、不打印第一步的框/骨架/分数。
#
# 唯一用到第一步的地方：裁图窗口的位置和大小（crop_of 的输入）。因为「喂给模型的输入图」本身就是
# 按第一步框裁出来的，不读它就无法复现同一张图。除此之外全部来自 ylp640_320。
#
# 裁图/letterbox 逐行照 pose_exp.py 的 crop_of() + letterbox()，不跑模型（框与关键点读 pose_exp_results.json）。
import json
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
IDS = ['#3', '#8']

D = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows_ref = D['people']['ylp640']        # 仅为裁图窗口（见文件头说明）
rows_out = D['people']['ylp640_320']    # 图上一切、正文一切

FONT = 'C:/Windows/Fonts/msyh.ttc'
FONTB = 'C:/Windows/Fonts/msyhbd.ttc'
f12 = ImageFont.truetype(FONT, 12)
f13 = ImageFont.truetype(FONT, 13)
f14 = ImageFont.truetype(FONT, 14)
f16 = ImageFont.truetype(FONTB, 16)
f18 = ImageFont.truetype(FONTB, 18)

PAIRS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4),
         (0, 5), (0, 6)]


def foot_v3(p):
    """v3 脚点（任务书 §27）：(躯干x, 框底y − 半踝高差)。返回 640 口径像素。"""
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
    return tx * W, (b[3] - a) * H


def pick(rows, t):
    """取该时刻、脚点落在远区右侧那个人的检测。"""
    for tt, bs in rows:
        if abs(tt - t) > 1e-6:
            continue
        best = None
        for p in bs:
            fx, fy = foot_v3(p)
            if 430 < fx < 510 and 220 < fy < 248:
                if best is None or p['bbox'][0] < best['bbox'][0]:
                    best = p
        return best
    return None


def crop_of(fr, b):
    """逐行照 pose_exp.py crop_of()：b 是 640 口径像素框。"""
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


cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
panels, facts = [], []
for t in TARGET:
    idx = int(round(t * FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    assert ok, '取帧失败 %d' % idx
    p_ref = pick(rows_ref, t)     # 只为裁图窗口
    p = pick(rows_out, t)         # 图上/正文的一切
    assert p_ref and p, '没找到该人 t=%s' % t

    b_ref = [q * s for q, s in zip(p_ref['bbox'], (W, H, W, H))]
    crop, xi0, yi0, cw = crop_of(fr, b_ref)
    inp, r, dx, dy = letterbox(crop)      # 320x320，原尺寸

    im = Image.fromarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)

    # 归一化 → 原片像素 → 320 输入图像素
    def to_in(nx, ny):
        return (nx * VID_W - xi0) * r + dx, (ny * VID_H - yi0) * r + dy

    # 精修模型返回的框（1 px 绿线，原尺寸）
    m0, n0 = to_in(p['bbox'][0], p['bbox'][1])
    m1, n1 = to_in(p['bbox'][2], p['bbox'][3])
    dr.rectangle([m0, n0, m1, n1], outline=(0, 255, 90), width=1)

    # 骨架（1 px 黄线）+ 关键点
    kp = p['kpts']
    pts = [to_in(kp[i][0], kp[i][1]) for i in range(17)]
    for a, b in PAIRS:
        if kp[a][2] >= 0.2 and kp[b][2] >= 0.2:
            dr.line([pts[a], pts[b]], fill=(255, 226, 0), width=1)
    for i, (u, v) in enumerate(pts):
        if kp[i][2] < 0.2:
            continue
        rr = 2 if i in (5, 6, 11, 12, 15, 16) else 1
        col = (255, 70, 70) if i in (15, 16) else (0, 225, 255)
        dr.ellipse([u - rr, v - rr, u + rr, v + rr], fill=col)

    # v3 脚点（品红十字，臂长 4 px）
    fx, fy = foot_v3(p)
    fu, fv = to_in(fx / W, fy / H)
    dr.line([fu - 4, fv, fu + 4, fv], fill=(255, 0, 255), width=1)
    dr.line([fu, fv - 4, fu, fv + 4], fill=(255, 0, 255), width=1)

    # 同时留一份「原片像素」口径（两帧缩比不同，跨帧比较只能用这个）
    SX, SY = VID_W / W, VID_H / H
    facts.append(dict(t=t, idx=idx, cw=cw, r=r,
                      bw=(m1 - m0), bh=(n1 - n0), by=n1, bx0=m0, bx1=m1,
                      f=[fu, fv], in_pts=sum(1 for q in kp if q[2] >= 0.2),
                      a15=kp[15][2], a16=kp[16][2],
                      bw_o=(p['bbox'][2] - p['bbox'][0]) * VID_W,
                      bh_o=(p['bbox'][3] - p['bbox'][1]) * VID_H,
                      by_o=p['bbox'][3] * VID_H,
                      f_o=[fx * SX, fy * SY]))
    panels.append(im)
cap.release()

# ---------------- 拼图（两幅 320×320 原尺寸并排） ----------------
PW = SIZE
pad, gap = 14, 30
title_h, label_h = 62, 58
f0, f1 = facts[0], facts[1]

lines = [
    ('两图缩比不同（%.2f× vs %.2f×），图上像素不能直接相减。统一换回原片像素：' % (f0['r'], f1['r']),
     (150, 150, 150)),
    ('　　框宽 %.1f → %.1f px（%+.1f）　框高 %.1f → %.1f px（%+.1f）　框底 %.1f → %.1f px（%+.1f）'
     % (f0['bw_o'], f1['bw_o'], f1['bw_o'] - f0['bw_o'],
        f0['bh_o'], f1['bh_o'], f1['bh_o'] - f0['bh_o'],
        f0['by_o'], f1['by_o'], f1['by_o'] - f0['by_o']), (150, 220, 255)),
    ('　　脚点 x %.1f → %.1f（%+.1f）　脚点 y %.1f → %.1f（%+.1f）　—— 人没动'
     % (f0['f_o'][0], f1['f_o'][0], f1['f_o'][0] - f0['f_o'][0],
        f0['f_o'][1], f1['f_o'][1], f1['f_o'][1] - f0['f_o'][1]), (150, 220, 255)),
    ('两张都是原片 %.0f / %.0f px 见方的裁图放大 %.2f / %.2f 倍（双线性插值）得到的，细节并没有增加。'
     % (f0['cw'], f1['cw'], f0['r'], f1['r']), (255, 220, 120)),
    ('关键点置信度≥0.2 的 %d/17 与 %d/17；两踝 %.2f, %.2f → %.2f, %.2f。'
     % (f0['in_pts'], f1['in_pts'], f0['a15'], f0['a16'], f1['a15'], f1['a16']), (185, 185, 185)),
    ('本图不含第一步的任何输出：不画它的框、不报它的分数。', (128, 128, 128)),
    ('唯一例外——裁图窗口的位置与大小由第一步框决定，不读它就复现不出同一张输入图。', (128, 128, 128)),
]
LH = 21
foot_h = len(lines) * LH + 14

# 先量文字宽度，再决定画布多宽
need = max(int(f12.getlength(s)) for s, _ in lines)
need = max(need, int(f12.getlength('框 000×000 px（原片 000×000 px）')) + 4)
PW2 = pad + PW + gap + PW + pad
CW = max(PW2, need + pad * 2)
CH = title_h + label_h + PW + foot_h
canvas = Image.new('RGB', (CW, CH), (16, 16, 16))
dr = ImageDraw.Draw(canvas)

dr.text((pad, 10), '喂给精修模型的输入图：320×320，原尺寸显示（未放大）', font=f18, fill=(255, 255, 255))
dr.text((pad, 36), '绿框 = 模型返回的框　黄线/青点 = 模型返回的 17 个关键点与骨架　红点 = 踝　品红十字 = v3 脚点',
        font=f12, fill=(180, 180, 180))

for i, im in enumerate(panels):
    f = facts[i]
    x = pad + i * (PW + gap)
    dr.text((x, title_h - 2), 't = %.3f s　帧 %d　%s' % (f['t'], f['idx'], IDS[i]),
            font=f16, fill=(255, 255, 255))
    dr.text((x, title_h + 20), '框 %.0f×%.0f px（原片 %.0f×%.0f px）'
            % (f['bw'], f['bh'], f['bw_o'], f['bh_o']), font=f12, fill=(0, 235, 100))
    dr.text((x, title_h + 36), '本图由 %.0f px 放大 %.2f×' % (f['cw'], f['r']),
            font=f12, fill=(150, 150, 150))
    canvas.paste(im, (x, title_h + label_h))
    dr.rectangle([x - 1, title_h + label_h - 1, x + PW, title_h + label_h + PW],
                 outline=(70, 70, 70), width=1)

y = title_h + label_h + PW + 12
for i, (s, col) in enumerate(lines):
    dr.text((pad, y + i * LH), s, font=f12, fill=col)

out = ROOT / '.screenshots' / 'ylp320_1180_input_native.png'
canvas.save(out)
print('saved', out, canvas.size)
for f in facts:
    print('t=%.3f 帧%d 裁图%.0f ×%.2f | 图内框 %.1f×%.1f | 原片框 %.1f×%.1f 框底 %.1f 脚点(%.1f,%.1f)'
          % (f['t'], f['idx'], f['cw'], f['r'], f['bw'], f['bh'],
             f['bw_o'], f['bh_o'], f['by_o'], f['f_o'][0], f['f_o'][1]))
