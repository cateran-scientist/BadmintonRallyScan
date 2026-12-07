# 【已停用】任务书 §31：第一步(YLP640)的输出不许消费。
# 本脚本会在图上画第一步框、并在正文报第一步的尺寸，属于被禁的用法。
# 想看「只含精修模型输出」的版本，用 _t_show_320_native.py。
# 若确需重跑本脚本做对比，必须：① 用户明确同意；② 命令行加 --i-have-consent。
#
# 只读：把 11.767s / 11.800s 那一帧真正喂给 YLP320 的输入图截出来，
# 在图上画出「第一步 YLP640 给的框（裁图依据）」和「YLP320 返回的框 + 骨架」。
# 裁图/letterbox 逐行照 pose_exp.py 的 crop_of() + letterbox()，不跑模型（框来自 pose_exp_results.json）。
import sys as _sys
if '--i-have-consent' not in _sys.argv:
    raise SystemExit('已停用：本脚本消费第一步(YLP640)结果，需用户同意后加 --i-have-consent 才能跑。'
                     ' 替代品：_t_show_320_native.py（只用精修模型输出）。')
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
ZOOM = 2                      # 320 图放大倍数

D = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows640 = D['people']['ylp640']
rows320 = D['people']['ylp640_320']

FONT = 'C:/Windows/Fonts/msyh.ttc'
FONTB = 'C:/Windows/Fonts/msyhbd.ttc'
f12 = ImageFont.truetype(FONT, 12)
f13 = ImageFont.truetype(FONT, 13)
f14 = ImageFont.truetype(FONT, 14)
f16 = ImageFont.truetype(FONTB, 16)
f20 = ImageFont.truetype(FONTB, 20)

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
panels = []
facts = []
for t in TARGET:
    idx = int(round(t * FPS))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    assert ok, '取帧失败 %d' % idx
    p1 = pick(rows640, t)      # 第一步框（裁图依据）
    p2 = pick(rows320, t)      # 第二步精修框 + 骨架
    assert p1 and p2, '没找到该人 t=%s' % t

    b1 = [q * s for q, s in zip(p1['bbox'], (W, H, W, H))]          # 640 口径
    b2 = [q * s for q, s in zip(p2['bbox'], (W, H, W, H))]
    crop, xi0, yi0, cw = crop_of(fr, b1)
    inp, r, dx, dy = letterbox(crop)

    # 归一化坐标 → 320 输入图坐标
    def to_in(px, py):   # px,py 是原片像素
        return (px - xi0) * r + dx, (py - yi0) * r + dy

    # 640 口径 → 原片
    b1p = [q * (VID_W / W) for q in b1]
    b2p = [q * (VID_W / W) for q in b2]

    big = cv2.resize(inp, (SIZE * ZOOM, SIZE * ZOOM), interpolation=cv2.INTER_NEAREST)
    im = Image.fromarray(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)

    # 输入图边界
    dr.rectangle([0, 0, SIZE * ZOOM - 1, SIZE * ZOOM - 1], outline=(90, 90, 90), width=2)

    # 第一步框（裁图依据）—— 灰色虚线
    u0, v0 = to_in(b1p[0], b1p[1])
    u1, v1 = to_in(b1p[2], b1p[3])
    u0, v0, u1, v1 = u0 * ZOOM, v0 * ZOOM, u1 * ZOOM, v1 * ZOOM
    for k in range(0, int(max(u1 - u0, v1 - v0)) + 1, 14):
        dr.line([u0 + k, v0, min(u0 + k + 7, u1), v0], fill=(170, 170, 170), width=2)
        dr.line([u0 + k, v1, min(u0 + k + 7, u1), v1], fill=(170, 170, 170), width=2)
        dr.line([u0, v0 + k, u0, min(v0 + k + 7, v1)], fill=(170, 170, 170), width=2)
        dr.line([u1, v0 + k, u1, min(v0 + k + 7, v1)], fill=(170, 170, 170), width=2)

    # 第二步返回的框 —— 绿色实线
    m0, n0 = to_in(b2p[0], b2p[1])
    m1, n1 = to_in(b2p[2], b2p[3])
    m0, n0, m1, n1 = m0 * ZOOM, n0 * ZOOM, m1 * ZOOM, n1 * ZOOM
    dr.rectangle([m0, n0, m1, n1], outline=(0, 255, 90), width=3)

    # 骨架
    kp = p2['kpts']
    pts = []
    for i in range(17):
        x, y = kp[i][0] * VID_W, kp[i][1] * VID_H
        u, v = to_in(x, y)
        pts.append((u * ZOOM, v * ZOOM))
    for a, b in PAIRS:
        if kp[a][2] >= 0.2 and kp[b][2] >= 0.2:
            dr.line([pts[a], pts[b]], fill=(255, 230, 0), width=3)
    for i, (u, v) in enumerate(pts):
        if kp[i][2] < 0.2:
            continue
        rr = 5 if i in (5, 6, 11, 12, 15, 16) else 3
        col = (255, 80, 80) if i in (15, 16) else (0, 220, 255)
        dr.ellipse([u - rr, v - rr, u + rr, v + rr], outline=col, width=2)

    # 脚点
    fx, fy = foot_v3(p2)
    fu, fv = to_in(fx * (VID_W / W), fy * (VID_H / H))
    fu, fv = fu * ZOOM, fv * ZOOM
    dr.ellipse([fu - 7, fv - 7, fu + 7, fv + 7], outline=(255, 0, 255), width=3)
    dr.line([fu - 12, fv, fu + 12, fv], fill=(255, 0, 255), width=1)
    dr.line([fu, fv - 12, fu, fv + 12], fill=(255, 0, 255), width=1)

    bw = b2[2] - b2[0]; bh = b2[3] - b2[1]
    bw_in = (b2p[2] - b2p[0]) * r; bh_in = (b2p[3] - b2p[1]) * r

    # 图内右下角：框在输入图里的像素尺寸
    tag = '%d×%d px' % (round(bw_in), round(bh_in))
    tw = dr.textlength(tag, font=f13)
    dr.rectangle([SIZE * ZOOM - tw - 16, SIZE * ZOOM - 28, SIZE * ZOOM - 4, SIZE * ZOOM - 4],
                 fill=(0, 0, 0))
    dr.text((SIZE * ZOOM - tw - 10, SIZE * ZOOM - 26), tag, font=f13, fill=(0, 255, 90))

    b1long = max(b1[2] - b1[0], b1[3] - b1[1])
    facts.append(dict(t=t, idx=idx, crop_side=cw, r=r, bw640=bw, bh640=bh,
                      by640=b2[3], bw320=bw_in, bh320=bh_in, b1long=b1long))
    panels.append(im)
cap.release()

# ---- 拼图 ----
pad, head, foot = 16, 100, 196
PW = SIZE * ZOOM
canvas = Image.new('RGB', (pad + PW * 2 + pad, head + PW + foot), (18, 18, 18))
dr = ImageDraw.Draw(canvas)
dr.text((pad, 12), 'YLP320 真正吃到的输入图：320×320 的裁图（已放大 2 倍显示）', font=f20, fill=(255, 255, 255))
dr.text((pad, 44), '灰虚线 = 第一步 YLP640 给的框（裁图按它）　绿框 = YLP320 返回的框　黄线 = 骨架　红=踝　品红十字 = v3 脚点',
        font=f14, fill=(185, 185, 185))

for i, im in enumerate(panels):
    f = facts[i]
    x = pad + i * PW
    dr.text((x, head - 24), 't = %.3f s   帧 %d   （这一帧的号：%s）'
            % (f['t'], f['idx'], '#3' if i == 0 else '#8'), font=f16, fill=(255, 255, 255))
    canvas.paste(im, (x, head))

y = head + PW + 12
f0, f1 = facts[0], facts[1]
lines = [
    ('裁图：从 1920×1080 原片裁 %d×%d 正方形（= 第一步框长边 %.1f px × 1.25 × 3），再缩到 320×320（×%.2f）'
     % (f0['crop_side'], f0['crop_side'], f0['b1long'], f0['r']), (190, 190, 190)),
    ('左右比例尺差 %+.0f%%（裁图 %d / %d px）；框和骨架都按各自真实输入坐标画，没有为了对齐而缩放。'
     % (100 * (f1['r'] / f0['r'] - 1), f0['crop_side'], f1['crop_side']), (150, 150, 150)),
    ('绿框 = YLP320 返回：640 口径 %.1f×%.1f px → 原片 %.0f×%.0f px → 320 输入图里 %.0f×%.0f px。'
     % (f0['bw640'], f0['bh640'], f0['bw640'] * 3, f0['bh640'] * 3, f0['bw320'], f0['bh320']), (190, 190, 190)),
    ('换算：320 图上的 1 px = 640 口径 %.2f px。模型看到的不是「37 像素的小人」，是 %d 像素高的人。'
     % (1 / (f0['r'] * 3), round(f0['bh320'])), (255, 220, 120)),
    ('灰虚线（第一步框）长边 %.1f → %.1f（%+.1f px），YLP320 把它修回 %.1f → %.1f（%+.1f px）——第二步在压制第一步的抖动。'
     % (f0['b1long'], f1['b1long'], f1['b1long'] - f0['b1long'],
        f0['bh640'], f1['bh640'], f1['bh640'] - f0['bh640']), (150, 220, 255)),
    ('两帧对照：框宽 %.1f → %.1f（%+.2f px）　框底 y %.1f → %.1f（%+.2f px）—— 人没动，动的是框底半像素和踝点。'
     % (f0['bw640'], f1['bw640'], f1['bw640'] - f0['bw640'],
        f0['by640'], f1['by640'], f1['by640'] - f0['by640']), (150, 220, 255)),
]
for i, (s, col) in enumerate(lines):
    dr.text((pad, y + i * 27), s, font=f14, fill=col)

out = ROOT / '.screenshots' / 'ylp320_1180_input.png'
canvas.save(out)
print('saved', out, canvas.size)
for f in facts:
    print('t=%.3f 裁图%d px 缩放%.3f 框640 %.1fx%.1f 框原片 %.0fx%.0f 框320 %.0fx%.0f'
          % (f['t'], f['crop_side'], f['r'], f['bw640'], f['bh640'],
             f['bw640'] * 3, f['bh640'] * 3, f['bw320'], f['bh320']))
