# -*- coding: utf-8 -*-
"""把「同一个人同一帧两个框」与「骨架去重误杀」的每一帧画出来：框 + 17 点骨架 + 标注。
   只读数据与视频，输出 PNG 到 sig/dupfig/。"""
import json, os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
DIAG = json.load(open('_t_dup_diag.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
FOUT = 'sig/dupfig'
os.makedirs(FOUT, exist_ok=True)

FONT = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 26)
FONT_S = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 22)
FONT_B = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc', 30)

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def skel(a, b):
    ka, kb = a.get('kpts'), b.get('kpts')
    if not ka or not kb or len(ka) < 17 or len(kb) < 17:
        return -1, -1
    H = max((a['bbox'][3] - a['bbox'][1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    sh = ok = 0
    for j in range(17):
        if not (ka[j][2] >= 0.4) or not (kb[j][2] >= 0.4):
            continue
        sh += 1
        d = (((ka[j][0] - kb[j][0]) * 640) ** 2 + ((ka[j][1] - kb[j][1]) * 360) ** 2) ** 0.5
        if d <= 0.05 * H:
            ok += 1
    return (sh, ok / sh) if sh >= 4 else (-1, -1)


def iou_cont(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0, 0
    ar = lambda z: (z[2] - z[0]) * (z[3] - z[1])
    ua = ar(a) + ar(b) - inter
    return inter / ua, inter / min(ar(a), ar(b))


def draw_case(f, hi_idx, lo_idx, title, note, fname, crop=None):
    cap = cv2.VideoCapture('annot.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit('读不到帧 %d' % f)
    H, W = fr.shape[:2]
    img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    ds = rows[f][1]

    if crop is None:
        acc = list(ds[hi_idx]['bbox'])
        if lo_idx is not None:
            b = ds[lo_idx]['bbox']
            acc = [min(acc[0], b[0]), min(acc[1], b[1]), max(acc[2], b[2]), max(acc[3], b[3])]
        mw = (acc[2] - acc[0]) * 0.45
        mh = (acc[3] - acc[1]) * 0.45
        crop = [max(0, acc[0] - mw), max(0, acc[1] - mh), min(1, acc[2] + mw), min(1, acc[3] + mh)]
    x0, y0, x1, y1 = crop[0] * W, crop[1] * H, crop[2] * W, crop[3] * H
    # 保持 4:3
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
    sub = img.crop((int(x0), int(y0), int(x1), int(y1)))

    VW, VH = 1180, int(1180 * (y1 - y0) / (x1 - x0))
    sub = sub.resize((VW, VH), Image.LANCZOS)
    sx, sy = VW / (x1 - x0), VH / (y1 - y0)

    panel_h = 150
    canvas = Image.new('RGB', (VW, VH + panel_h), (250, 250, 248))
    canvas.paste(sub, (0, 0))
    dr = ImageDraw.Draw(canvas, 'RGBA')

    def P(nx, ny):
        return ((nx * W - x0) * sx, (ny * H - y0) * sy)

    COLORS = [(0, 120, 255), (16, 160, 60), (220, 60, 60), (150, 60, 200), (200, 150, 0)]
    # 先画所有框的骨架（细、淡），再重点画两个
    order = [k for k in range(len(ds)) if k not in (hi_idx, lo_idx)] + [k for k in (hi_idx, lo_idx) if k is not None]
    for k in order:
        p = ds[k]
        b = p['bbox']
        col = COLORS[k % len(COLORS)]
        emph = k in (hi_idx, lo_idx)
        lw = 4 if emph else 1
        bx0, by0 = P(b[0], b[1])
        bx1, by1 = P(b[2], b[3])
        dr.rectangle([bx0, by0, bx1, by1], outline=col + ((255,) if emph else (90,)), width=lw)
        if emph:
            kp = p['kpts']
            for a, c in BONES:
                if kp[a][2] < 0.35 or kp[c][2] < 0.35:
                    continue
                pa, pc = P(kp[a][0], kp[a][1]), P(kp[c][0], kp[c][1])
                dr.line([pa, pc], fill=col + (220,), width=3)
            for j in range(17):
                if kp[j][2] < 0.35:
                    continue
                px, py = P(kp[j][0], kp[j][1])
                dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col + (255,))
        # 编号
        dr.rectangle([bx0, by0 - 30, bx0 + 112, by0 - 2], fill=col + (235,))
        dr.text((bx0 + 6, by0 - 29), '#%d  %.2f' % (k, p['score']), font=FONT_S, fill=(255, 255, 255))

    # 面板文字
    dr.rectangle([0, VH, VW, VH + panel_h], fill=(250, 250, 248))
    dr.text((18, VH + 10), title, font=FONT_B, fill=(20, 20, 20))
    y = VH + 52
    for line in note:
        dr.text((18, y), line, font=FONT, fill=(60, 60, 60))
        y += 32
    dr.text((VW - 250, VH + 10), '', font=FONT_S, fill=(120, 120, 120))
    canvas.save(os.path.join(FOUT, fname), quality=95)
    print('  ->', fname, canvas.size)


def panel_lines(f, hi, lo, label_hi, label_lo):
    a, b = rows[f][1][hi], rows[f][1][lo]
    iou, cont = iou_cont(a['bbox'], b['bbox'])
    sh, ag = skel(a, b)
    ha = (a['bbox'][3] - a['bbox'][1]) * 1080
    hb = (b['bbox'][3] - b['bbox'][1]) * 1080
    return [
        '%s：分数 %.2f，框高 %.0f px，来自第 %s 个第一步框' % (label_hi, a['score'], ha, a.get('src')),
        '%s：分数 %.2f，框高 %.0f px，来自第 %s 个第一步框' % (label_lo, b['score'], hb, b.get('src')),
        '两框重叠：交并比 %.2f　包含度 %.2f（小框有 %.0f%% 落在大框里）' % (iou, cont, cont * 100),
        '两框骨架一致率 %.2f（17 点里两框都可信 %d 点）' % (ag, sh),
    ]


print('=== A. 骨架去重会误杀的 5 例（cici 的小框被张鹏宇的大框吃掉）===')
killed = [r for r in DIAG['killed'] if r['who'] is not None and r['left'] == 0]
for n, r in enumerate(sorted(killed, key=lambda z: z['f']), 1):
    f = r['f']
    hi, lo = r['q'], r['k']
    lines = panel_lines(f, hi, lo, '张鹏宇（大框）', 'cici（小框）')
    draw_case(f, hi, lo,
              '第 %d 例　帧 %d　%s　cici 这一帧唯一的框会被砍掉' % (n, f, '%d:%05.2f' % (f // 1800, (f % 1800) / 30)),
              lines, 'kill_%02d_f%04d.png' % (n, f))

print('=== B. 同一个人同一帧两个框（对照，应该被砍）===')
for f, hi, lo in [(1279, 1, 2), (3028, 0, 1), (4992, 0, 1)]:
    ds = rows[f][1]
    # hi = 高分框
    if ds[hi]['score'] < ds[lo]['score']:
        hi, lo = lo, hi
    w = int(round(GT['frames'][f][0]['who'])) if GT['frames'][f] else 0
    # 用真值找人名：取该帧里与 hi 框坐标一致的那条
    key = lambda b: ','.join('%.6f' % x for x in b)
    m = {key(d['bbox']): d['who'] for d in GT['frames'][f]}
    w = m.get(key(ds[hi]['bbox']), 0)
    nm = names[w] if w is not None and w >= 0 else '?'
    lines = panel_lines(f, hi, lo, nm + '（全身框）', nm + '（半身框）')
    draw_case(f, hi, lo,
              '对照　帧 %d　%s　同一人两个框，骨架 %.2f' % (f, '%d:%05.2f' % (f // 1800, (f % 1800) / 30),
                                                        skel(ds[hi], ds[lo])[1]),
              lines, 'same_%04d.png' % f)

print('\n输出目录：', FOUT)
