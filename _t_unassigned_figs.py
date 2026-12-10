# -*- coding: utf-8 -*-
"""把「检测器给了框、但追踪器没给号」的真人检测画出来（推荐方案下 49 条）。
   每张图标出该帧所有框，重点框那个没拿到号的。只读。"""
import json, os
import cv2
from PIL import Image, ImageDraw, ImageFont

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
FOUT = 'sig/unassigned'
os.makedirs(FOUT, exist_ok=True)

FONT = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 25)
FONT_S = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 21)
FONT_B = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc', 29)
BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
KEY = lambda b: ','.join('%.6f' % x for x in b)


def draw(f, hi, title, note, fname):
    cap = cv2.VideoCapture('annot.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cap.release()
    H, W = fr.shape[:2]
    img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    ds = rows[f][1]
    a = list(ds[hi]['bbox'])
    mw, mh = (a[2] - a[0]) * 1.1, (a[3] - a[1]) * 1.1
    crop = [max(0, a[0] - mw), max(0, a[1] - mh), min(1, a[2] + mw), min(1, a[3] + mh)]
    x0, y0, x1, y1 = crop[0] * W, crop[1] * H, crop[2] * W, crop[3] * H
    cw, ch = x1 - x0, y1 - y0
    if cw / ch > 4 / 3:
        need = cw * 3 / 4
        y0 -= (need - ch) / 2
        y1 = y0 + need
    else:
        need = ch * 4 / 3
        x0 -= (need - cw) / 2
        x1 = x0 + need
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(H, y1)
    VW = 1180
    VH = int(VW * (y1 - y0) / (x1 - x0))
    sub = img.crop((int(x0), int(y0), int(x1), int(y1))).resize((VW, VH), Image.LANCZOS)
    sx, sy = VW / (x1 - x0), VH / (y1 - y0)
    band = 30 + 30 * len(note) + 20
    canvas = Image.new('RGB', (VW, VH + 60 + band), (252, 252, 250))
    canvas.paste(sub, (0, 0))
    dr = ImageDraw.Draw(canvas, 'RGBA')

    def P(nx, ny):
        return ((nx * W - x0) * sx, (ny * H - y0) * sy)

    COL = [(120, 120, 120), (30, 90, 220), (20, 140, 70), (140, 60, 190), (190, 140, 0)]
    for k, p in enumerate(ds):
        b = p['bbox']
        emph = k == hi
        col = (210, 50, 50) if emph else COL[k % len(COL)]
        bx0, by0 = P(b[0], b[1])
        bx1, by1 = P(b[2], b[3])
        dr.rectangle([bx0, by0, bx1, by1], outline=col + ((255,) if emph else (80,)), width=4 if emph else 2)
        if emph:
            kp = p['kpts']
            for aa, bb in BONES:
                if kp[aa][2] < 0.35 or kp[bb][2] < 0.35:
                    continue
                dr.line([P(kp[aa][0], kp[aa][1]), P(kp[bb][0], kp[bb][1])], fill=col + (215,), width=3)
            for j in range(17):
                if kp[j][2] < 0.35:
                    continue
                px, py = P(kp[j][0], kp[j][1])
                dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col + (255,))
        lab = ('没给号 %.2f' % p['score']) if emph else ('#%d %.2f' % (k, p['score']))
        dr.rectangle([bx0, by0 - 27, bx0 + 132, by0 - 3], fill=col + (240,))
        dr.text((bx0 + 6, by0 - 28), lab, font=FONT_S, fill=(255, 255, 255))
    dr.rectangle([0, VH, VW, VH + 60], fill=(238, 238, 234))
    dr.text((16, VH + 12), title, font=FONT_B, fill=(15, 15, 15))
    y = VH + 60
    for line in note:
        dr.text((16, y + 8), line, font=FONT, fill=(55, 55, 55))
        y += 30
    canvas.save(os.path.join(FOUT, fname))
    print('  ->', fname)


U = json.load(open('_t_unassigned_solo.json', encoding='utf-8'))
print('真丢号 %d 条' % len(U))
by = {}
for u in U:
    by.setdefault(names[u['who']], []).append(u)
for k, v in sorted(by.items(), key=lambda z: -len(z[1])):
    print('  %-5s %2d 条  分数 %.2f~%.2f  框高 %.0f~%.0f  时段 %.1f~%.1fs'
          % (k, len(v), min(x['score'] for x in v), max(x['score'] for x in v),
             min(x['h'] for x in v), max(x['h'] for x in v),
             min(x['f'] for x in v) / 30, max(x['f'] for x in v) / 30))

# 每人挑一条「分数最低」的 + 一条「框最高」的，最多 6 张
picked = []
for k, v in sorted(by.items(), key=lambda z: -len(z[1])):
    picked.append(sorted(v, key=lambda z: z['score'])[0])
picked = picked[:6]
print('\n出图 %d 张' % len(picked))
for n, u in enumerate(picked, 1):
    f = u['f']
    ds = rows[f][1]
    # 找该条对应哪个检测
    hi = None
    for k, p in enumerate(ds):
        if KEY(p['bbox']) == KEY(u['bbox']):
            hi = k
            break
    if hi is None:
        continue
    note = [
        '这一帧模型给出了 %d 个框；红框是 %s 在这一帧**唯一**的框，它没有拿到号。' % (len(ds), names[u['who']]),
        '原因：它的置信分数只有 %.2f，低于「出生分数门」0.35 ⇒ 不许开新号；同时它离这个人的旧号太远，也没能挂上去。'
        % u['score'],
        '框高 %.0f px。同帧别人的框高：%s px。'
        % (u['h'], '/'.join(str(int((q['bbox'][3] - q['bbox'][1]) * 1080)) for q in ds if q is not ds[hi]) or '—'),
        '代价：这一帧这个人在画面上没有号。前后帧通常能接上，所以它算「短缺口」不算「断链」。',
    ]
    draw(f, hi, '没拿到号　第 %d 例　%d:%05.2f　%s' % (n, f // 1800, (f % 1800) / 30, names[u['who']]),
         note, 'un_%02d_f%04d.png' % (n, f))
print('输出目录：', FOUT)
