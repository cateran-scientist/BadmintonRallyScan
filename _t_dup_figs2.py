# -*- coding: utf-8 -*-
"""出图：① 只看骨架会误杀的 6 例（cici 站在张鹏宇身后，框被大框包住）
        ② 同一个人同一帧两个框的对照 ③ 另一类「被包住」的异人（顶差大）
   只读数据与视频，输出 PNG 到 sig/dupfig/。"""
import json, os
import cv2
from PIL import Image, ImageDraw, ImageFont

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
FOUT = 'sig/dupfig'
os.makedirs(FOUT, exist_ok=True)

FONT = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 25)
FONT_S = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 21)
FONT_B = ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc', 29)

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
KEY = lambda b: ','.join('%.6f' % x for x in b)
GTS = [{KEY(d['bbox']): d['who'] for d in L} for L in GT['frames']]


def measure(a, b):
    ar = lambda z: max(0, z[2] - z[0]) * max(0, z[3] - z[1])
    ix = max(0, min(a['bbox'][2], b['bbox'][2]) - max(a['bbox'][0], b['bbox'][0]))
    iy = max(0, min(a['bbox'][3], b['bbox'][3]) - max(a['bbox'][1], b['bbox'][1]))
    it = ix * iy
    iou = it / (ar(a['bbox']) + ar(b['bbox']) - it) if it > 0 else 0
    cont = it / min(ar(a['bbox']), ar(b['bbox'])) if it > 0 else 0
    H = max((a['bbox'][3] - a['bbox'][1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    sh = 0
    ds = []
    for j in range(17):
        if a['kpts'][j][2] < 0.4 or b['kpts'][j][2] < 0.4:
            continue
        sh += 1
        ds.append(((((a['kpts'][j][0] - b['kpts'][j][0]) * 640) ** 2 +
                    ((a['kpts'][j][1] - b['kpts'][j][1]) * 360) ** 2) ** 0.5) / H)
    dev = sum(ds) / len(ds) if ds else 9
    topd = abs(a['bbox'][1] - b['bbox'][1]) * 360
    return dict(iou=iou, cont=cont, shared=sh, dev=dev, topd=topd,
                h1=(a['bbox'][3] - a['bbox'][1]) * 1080, h2=(b['bbox'][3] - b['bbox'][1]) * 1080)


def draw(f, hi, lo, title, note, fname, crop=None):
    cap = cv2.VideoCapture('annot.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    cap.release()
    H, W = fr.shape[:2]
    img = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    ds = rows[f][1]
    if crop is None:
        a, b = list(ds[hi]['bbox']), list(ds[lo]['bbox'])
        u = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
        mw, mh = (u[2] - u[0]) * 0.45, (u[3] - u[1]) * 0.45
        crop = [max(0, u[0] - mw), max(0, u[1] - mh), min(1, u[2] + mw), min(1, u[3] + mh)]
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

    COL = [(30, 90, 220), (20, 140, 70), (200, 55, 55), (140, 60, 190), (190, 140, 0)]
    order = [k for k in range(len(ds)) if k not in (hi, lo)] + [hi, lo]
    for k in order:
        p = ds[k]
        b = p['bbox']
        col = COL[k % len(COL)]
        emph = k in (hi, lo)
        bx0, by0 = P(b[0], b[1])
        bx1, by1 = P(b[2], b[3])
        dr.rectangle([bx0, by0, bx1, by1], outline=col + ((255,) if emph else (70,)), width=4 if emph else 2)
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
        dr.rectangle([bx0, by0 - 27, bx0 + 108, by0 - 3], fill=col + (240,))
        dr.text((bx0 + 6, by0 - 28), '#%d %.2f' % (k, p['score']), font=FONT_S, fill=(255, 255, 255))

    dr.rectangle([0, VH, VW, VH + 60], fill=(238, 238, 234))
    dr.text((16, VH + 12), title, font=FONT_B, fill=(15, 15, 15))
    y = VH + 60
    for line in note:
        dr.text((16, y + 8), line, font=FONT, fill=(55, 55, 55))
        y += 30
    canvas.save(os.path.join(FOUT, fname))
    print('  ->', fname, canvas.size)


def pick(f, want_who):
    ds = rows[f][1]
    best = None
    for k, p in enumerate(ds):
        if GTS[f].get(KEY(p['bbox'])) == want_who:
            if best is None or p['score'] > ds[best]['score']:
                best = k
    return best


W_CICI = names.index('cici') if 'cici' in names else None
W_ZPY = names.index('张鹏宇') if '张鹏宇' in names else None

print('=== A. 只看骨架会误杀的 6 例 ===')
for n, f in enumerate([4928, 4929, 4958, 4960, 4962, 4964], 1):
    lo = pick(f, W_CICI)
    hi = pick(f, W_ZPY)
    if lo is None or hi is None:
        print('  跳过帧 %d（找不到人）' % f)
        continue
    m = measure(rows[f][1][hi], rows[f][1][lo])
    ds = rows[f][1]
    others = sum(1 for k, p in enumerate(ds)
                 if k != lo and GTS[f].get(KEY(p['bbox'])) == W_CICI)
    note = [
        '紫色小框里是 cici（站在网前，半个身子被前面的张鹏宇挡住）；蓝色大框里是张鹏宇，整个人。',
        '张鹏宇 %.2f 分、框高 %.0f px；cici %.2f 分、框高 %.0f px。小框 %.0f%% 落在大框里，两框上边缘只差 %.1f px。'
        % (ds[hi]['score'], m['h1'], ds[lo]['score'], m['h2'], m['cont'] * 100, m['topd']),
        '骨架重合：两框都可信的关节 %d 个，平均位置差 %.3f×框高 —— 数字上「很像同一个人」，其实是两个人。'
        % (m['shared'], m['dev']),
        '只看骨架一致率就会砍掉这个框，cici 这一帧就%s。' % ('完全没有框了' if others == 0 else '少一个框'),
    ]
    draw(f, hi, lo, '第 %d 例　%d:%05.2f　cici 被张鹏宇的框整个包住' % (n, f // 1800, (f % 1800) / 30),
         note, 'kill_%02d_f%04d.png' % (n, f))

print('=== B. 同一个人同一帧两个框（该砍）===')
for f in (1279, 3028, 4992):
    ds = rows[f][1]
    cand = [k for k in range(len(ds)) if GTS[f].get(KEY(ds[k]['bbox'])) not in (None, -1)]
    if len(cand) < 2:
        continue
    hi = max(cand, key=lambda k: ds[k]['score'])
    lo = None
    for k in cand:
        if k != hi and measure(ds[k], ds[hi])['cont'] >= 0.95:
            lo = k
            break
    if lo is None:
        continue
    m = measure(ds[hi], ds[lo])
    w = GTS[f].get(KEY(ds[hi]['bbox']))
    nm = names[w] if (w is not None and w >= 0) else '?'
    note = [
        '同一个人（%s）被检出两次：绿色是到脚的全身框（%.2f 分、%.0f px），红色是只到腰的半身框（%.2f 分、%.0f px）。'
        % (nm, ds[hi]['score'], m['h1'], ds[lo]['score'], m['h2']),
        '两框上边缘差 %.1f px，小框 %.0f%% 落在里面，共同关节 %d 个、平均位置差只有 %.3f×框高。'
        % (m['topd'], m['cont'] * 100, m['shared'], m['dev']),
        '结论：同一个人。多出来的半身框应该砍掉 —— 它的框底停在腰上，会把脚点读偏 2~4 米。',
    ]
    draw(f, hi, lo, '对照　%d:%05.2f　%s 同帧两个框' % (f // 1800, (f % 1800) / 30, nm),
         note, 'same_%04d.png' % f)

print('=== C. 另一类「被包住」的异人 ===')
f = 3031
ds = rows[f][1]
cand = [k for k in range(len(ds)) if GTS[f].get(KEY(ds[k]['bbox'])) not in (None, -1)]
best = None
for i in cand:
    for j in cand:
        if i >= j:
            continue
        m = measure(ds[i], ds[j])
        if m['cont'] >= 0.85 and (best is None or m['cont'] > best[2]['cont']):
            best = (i, j, m)
if best:
    i, j, m = best
    wi = GTS[f].get(KEY(ds[i]['bbox']))
    wj = GTS[f].get(KEY(ds[j]['bbox']))
    note = [
        '%s（%.2f 分、%.0f px）的框把 %s（%.2f 分、%.0f px）整个包住，包含度 %.0f%%。'
        % (names[wi], ds[i]['score'], m['h1'], names[wj], ds[j]['score'], m['h2'], m['cont'] * 100),
        '但两框上边缘差 %.1f px、共同关节 %d 个、平均位置差 %.3f×框高 —— 是两个挨得很近的人。'
        % (m['topd'], m['shared'], m['dev']),
        '结论：光看「一个框被另一个包住」会砍错人，必须同时看「上边缘是否同线」和「骨架是否真的重合」。',
    ]
    draw(f, i, j, '对照　%d:%05.2f　%s 的框包住 %s，但不是同一人'
         % (f // 1800, (f % 1800) / 30, names[wi], names[wj]), note, 'near_%04d.png' % f)

print('输出目录：', FOUT)
