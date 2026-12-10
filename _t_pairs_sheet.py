# -*- coding: utf-8 -*-
"""出两张拼图，把「同一个人两个框」和「两个不同的人」全部摆出来，方便肉眼核对判据。

输出：
  sig/dupdiag/all_same.png   同一个人、同一帧两个框（该砍）
  sig/dupdiag/all_diff.png   不同的人、一个框被另一个包住（不能砍）
每格下面标：时间、是谁、平移 / 形状1 / 旧平均位置差 —— 就是判据用的那三个量。
"""
import json, os, itertools, math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import pose_exp as P

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
nF = min(len(rows), len(GT['frames']))
VID_W, VID_H = P.VID_W, P.VID_H
FOUT = 'sig/dupdiag'
os.makedirs(FOUT, exist_ok=True)

FONT = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 17)
FONT_H = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc', 22)
BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
KEY = lambda b: ','.join('%.6f' % x for x in b)
GTS = [{KEY(d['bbox']): d['who'] for d in L} for L in GT['frames']]


def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def cont(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    return it / min(area(a), area(b)) if it > 0 else 0


def feats(a, b):
    ka, kb = a['kpts'], b['kpts']
    Hpx = max((a['bbox'][3] - a['bbox'][1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    shared = [j for j in range(17) if ka[j][2] >= 0.4 and kb[j][2] >= 0.4]
    if len(shared) < 4 or Hpx <= 1:
        return None
    pa = [[ka[j][0] * 640, ka[j][1] * 360] for j in shared]
    pb = [[kb[j][0] * 640, kb[j][1] * 360] for j in shared]
    dev = sum(math.hypot(x[0] - y[0], x[1] - y[1]) for x, y in zip(pa, pb)) / len(pa) / Hpx

    def tor(p):
        k = p['kpts']
        if min(k[5][2], k[6][2], k[11][2], k[12][2]) < 0.4:
            return None, None
        sh = [(k[5][0] + k[6][0]) / 2 * 640, (k[5][1] + k[6][1]) / 2 * 360]
        hp = [(k[11][0] + k[12][0]) / 2 * 640, (k[11][1] + k[12][1]) / 2 * 360]
        c = [(sh[0] + hp[0]) / 2, (sh[1] + hp[1]) / 2]
        L = math.hypot(sh[0] - hp[0], sh[1] - hp[1])
        return c, (L if L > 3 else None)
    ca, La = tor(a); cb, Lb = tor(b)
    trans = sh1 = None
    if ca and cb:
        trans = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / Hpx
        if La and Lb:
            ra = [[q[0] - ca[0], q[1] - ca[1]] for q in pa]
            rb = [[q[0] - cb[0], q[1] - cb[1]] for q in pb]
            sh1 = sum(math.hypot(x[0] / La - y[0] / Lb, x[1] / La - y[1] / Lb)
                      for x, y in zip(ra, rb)) / len(ra)
    return dict(dev=dev, trans=trans, shape1=sh1, shared=len(shared))


pairs = []
for f in range(nF):
    ds = rows[f][1]
    lab = [GTS[f].get(KEY(p['bbox'])) if f < len(GTS) else None for p in ds]
    for i, j in itertools.combinations(range(len(ds)), 2):
        if lab[i] is None or lab[j] is None or lab[i] < 0 or lab[j] < 0:
            continue
        if cont(ds[i]['bbox'], ds[j]['bbox']) < 0.85 and cont(ds[j]['bbox'], ds[i]['bbox']) < 0.85:
            continue
        ft = feats(ds[i], ds[j])
        if ft is None:
            continue
        big, small = (ds[i], ds[j]) if area(ds[i]['bbox']) >= area(ds[j]['bbox']) else (ds[j], ds[i])
        pairs.append(dict(f=f, same=(lab[i] == lab[j]),
                          who=names[lab[i]] if lab[i] == lab[j] else names[lab[i]] + '/' + names[lab[j]],
                          big=big, small=small, **ft))
pairs.sort(key=lambda z: (z['f'], z['who']))
print('合计 %d 对（同人 %d / 异人 %d）'
      % (len(pairs), sum(1 for p in pairs if p['same']), sum(1 for p in pairs if not p['same'])))

# 逐帧取图（按帧号顺序，顺序 seek 快一些）
need = sorted({p['f'] for p in pairs})
cap = cv2.VideoCapture('annot.mp4')
frames = {}
for f in need:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if ok:
        frames[f] = fr
cap.release()
print('取到 %d 帧' % len(frames))

CW, CH = 300, 250          # 每格画面尺寸
CAPH = 46                  # 说明文字高度


def draw_cell(p):
    fr = frames.get(p['f'])
    if fr is None:
        return Image.new('RGB', (CW, CH + CAPH), (25, 25, 25))
    b1, b2 = p['big']['bbox'], p['small']['bbox']
    x0 = min(b1[0], b2[0]) * VID_W - 40
    y0 = min(b1[1], b2[1]) * VID_H - 30
    x1 = max(b1[2], b2[2]) * VID_W + 40
    y1 = max(b1[3], b2[3]) * VID_H + 30
    x0 = max(0, int(x0)); y0 = max(0, int(y0))
    x1 = min(VID_W, int(x1)); y1 = min(VID_H, int(y1))
    if x1 - x0 < 20 or y1 - y0 < 20:
        return Image.new('RGB', (CW, CH + CAPH), (25, 25, 25))
    crop = fr[y0:y1, x0:x1].copy()
    sx, sy = CW / (x1 - x0), CH / (y1 - y0)
    crop = cv2.resize(crop, (CW, CH), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(img, 'RGBA')
    for p_, col in ((p['big'], (60, 170, 255)), (p['small'], (255, 80, 80))):
        bb = p_['bbox']
        q = [( (bb[0] * VID_W - x0) * sx, (bb[1] * VID_H - y0) * sy),
             ((bb[2] * VID_W - x0) * sx, (bb[3] * VID_H - y0) * sy)]
        dr.rectangle([q[0], q[1]], outline=col + (255,), width=3)
        k = p_['kpts']
        for (a, b) in BONES:
            if k[a][2] >= 0.4 and k[b][2] >= 0.4:
                dr.line([( (k[a][0] * VID_W - x0) * sx, (k[a][1] * VID_H - y0) * sy),
                         ( (k[b][0] * VID_W - x0) * sx, (k[b][1] * VID_H - y0) * sy)],
                        fill=col + (220,), width=2)
        for j in range(17):
            if k[j][2] >= 0.4:
                cx, cy = (k[j][0] * VID_W - x0) * sx, (k[j][1] * VID_H - y0) * sy
                dr.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=col + (255,))
    out = Image.new('RGB', (CW, CH + CAPH), (22, 25, 30))
    out.paste(img, (0, 0))
    dr2 = ImageDraw.Draw(out)
    t = p['f'] / 30
    dr2.text((6, CH + 2), '%d:%05.2f  %s' % (int(t // 60), t % 60, p['who']), font=FONT, fill=(230, 230, 230))
    s = '平移 %s  形状1 %s  旧 %s' % (
        '%.3f' % p['trans'] if p['trans'] is not None else '—',
        '%.3f' % p['shape1'] if p['shape1'] is not None else '—',
        '%.3f' % p['dev'])
    dr2.text((6, CH + 24), s, font=FONT, fill=(150, 190, 220))
    return out


def sheet(lst, path, title):
    if not lst:
        return
    COLS = 5
    nrow = (len(lst) + COLS - 1) // COLS
    W = COLS * CW + (COLS + 1) * 6
    Hh = 34 + nrow * (CH + CAPH + 6) + 6
    canvas = Image.new('RGB', (W, Hh), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((8, 6), title, font=FONT_H, fill=(240, 240, 240))
    for i, p in enumerate(lst):
        r, c = divmod(i, COLS)
        cell = draw_cell(p)
        canvas.paste(cell, (6 + c * (CW + 6), 34 + r * (CH + CAPH + 6)))
    canvas.save(path)
    print('%s  %d 对  %dx%d' % (path, len(lst), W, Hh))


# 清单：方便按时间在标注器里跳转核对
import csv
with open(os.path.join(FOUT, 'pairs.csv'), 'w', newline='', encoding='utf-8-sig') as fh:
    w = csv.writer(fh)
    w.writerow(['帧', '时间', '谁', '同一个人的两个框?', '整体平移(÷框高)', '缩放+对齐后形状差', '旧平均位置差', '共同关节数'])
    for p in pairs:
        t = p['f'] / 30
        w.writerow([p['f'], '%d:%05.2f' % (int(t // 60), t % 60), p['who'],
                    '是' if p['same'] else '否',
                    '%.3f' % p['trans'] if p['trans'] is not None else '',
                    '%.3f' % p['shape1'] if p['shape1'] is not None else '',
                    '%.3f' % p['dev'], p['shared']])
print('清单写出', os.path.join(FOUT, 'pairs.csv'))

sheet([p for p in pairs if p['same']], os.path.join(FOUT, 'all_same.png'),
      '同一个人、同一帧两个框（该砍掉小的那个）  蓝=大框  红=小框')
sheet([p for p in pairs if not p['same']], os.path.join(FOUT, 'all_diff.png'),
      '不同的人、一个框被另一个包住（不能砍）  蓝=大框  红=小框')
