# -*- coding: utf-8 -*-
"""出图核对：把指定的（追踪号, 帧号）裁出来拼图（1080p 原片，框外扩 40%）"""
import sys
from pathlib import Path
import numpy as np
import cv2
import json

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']

WORST = [
    (28, 3010, 'cici? #28 2997-3025'),
    (43, 5090, 'cici? #43 5084-5099'),
    (43, 5040, 'cici? #43 5003-5082'),
    (25, 2930, 'cici #25 2904-2954'),
    (22, 2630, 'cici #22 2583-2685'),
    (30, 3200, 'cici #30 3042-3334'),
    (34, 4700, 'cici #34 4606-4889'),
    (11, 710, 'zpy #11 694-733'),
    (27, 4720, 'zpy #27 4712-4730'),
    (1, 200, 'GUO #1'),
    (3, 200, 'LIANG #3'),
    (19, 2500, 'WU #19'),
    (21, 2480, 'cici #21'),
    (36, 4900, 'zpy #36 4852-5099'),
    (32, 4900, 'zh #32 4345-5058'),
]

# --zh：§30B.8(4) 核对「C 的 7 个错为什么全落在张华身上」——同一人跨 170 s 的衣着是否一致
ZH = [
    (2, 30, 'ZH #2 0-75  t=1.0s'),
    (2, 60, 'ZH #2 0-75  t=2.0s'),
    (2, 150, 'ZH #2 86-267 t=5.0s'),
    (2, 250, 'ZH #2 86-267 t=8.3s'),
    (6, 360, 'ZH #6 345-380 t=12.0s'),
    (31, 3400, 'ZH #31 3271-4264 t=113s'),
    (31, 4000, 'ZH #31 t=133s'),
    (32, 4400, 'ZH #32 4345-5058 t=147s'),
    (32, 4900, 'ZH #32 t=163s'),
    (32, 5090, 'ZH #32 5080-5099 t=170s'),
    (1, 200, 'GUO #1'),
    (3, 200, 'LIANG #3'),
]

ITEMS = ZH if '--zh' in sys.argv else WORST
OUT = 'idlab_zhang.png' if '--zh' in sys.argv else 'idlab_worst.png'

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
tiles = []
for (t, f, tag) in ITEMS:
    det = None
    for e in ROWS[f]['dets']:
        if e['id'] == t:
            det = e; break
    if det is None:
        print('缺', t, f); continue
    bb = det['bbox']
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, fr = cap.read()
    if not ok:
        print('读失败', f); continue
    w = (bb[2] - bb[0]) * W; h = (bb[3] - bb[1]) * H
    mx, my = 0.4 * w, 0.15 * h
    x0 = int(max(0, bb[0] * W - mx)); x1 = int(min(W, bb[2] * W + mx))
    y0 = int(max(0, bb[1] * H - my)); y1 = int(min(H, bb[3] * H + my))
    c = fr[y0:y1, x0:x1].copy()
    if c.size == 0:
        continue
    sc = 300.0 / c.shape[0]
    c = cv2.resize(c, (max(1, int(c.shape[1] * sc)), 300), interpolation=cv2.INTER_AREA)
    # 画框
    bx0 = int((bb[0] * W - x0) * sc); bx1 = int((bb[2] * W - x0) * sc)
    by0 = int((bb[1] * H - y0) * sc); by1 = int((bb[3] * H - y0) * sc)
    cv2.rectangle(c, (bx0, by0), (bx1, by1), (0, 0, 255), 2)
    cv2.putText(c, tag, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(c, '%.2fs' % (f / 30.0), (4, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(c)
cap.release()

ncol = 5
rows = (len(tiles) + ncol - 1) // ncol
tw = max(t.shape[1] for t in tiles); th = 300
out = np.full((rows * (th + 26), ncol * tw, 3), 20, np.uint8)
for i, t in enumerate(tiles):
    r, c = divmod(i, ncol)
    out[r * (th + 26):r * (th + 26) + th, c * tw:c * tw + t.shape[1]] = t
cv2.imwrite(str(ROOT / 'sig' / OUT), out)
print('已写 sig/%s  %dx%d  图块 %d' % (OUT, out.shape[1], out.shape[0], len(tiles)))
