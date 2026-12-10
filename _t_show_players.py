# -*- coding: utf-8 -*-
"""只读：抽几帧，把检测到的球员框裁出来放大拼图，用来肉眼确认衣着差异。
用户 2026-12-07 指出：业余球员没有队服，场上每个人衣着明显不同。
本脚本不做任何算法判断，只出图。只读，不写任何状态。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920, 1080

TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

# 选几个时刻：场上人多、轨迹稳定的时刻
want_t = [float(x) for x in sys.argv[1:]] or [30.0, 60.0, 100.0, 130.0]

by_t = {}
for r in ROWS:
    by_t[round(r['t'], 3)] = r

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

out_dir = ROOT / '.screenshots'
out_dir.mkdir(exist_ok=True)

for T in want_t:
    n_target = int(round(T * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, n_target)
    ok, fr = cap.read()
    if not ok:
        print('读不到帧 t=%.2f' % T)
        continue
    t = round(n_target / fps, 3)
    row = by_t.get(t)
    if row is None:
        # 找最近的一帧
        keys = sorted(by_t)
        t = min(keys, key=lambda k: abs(k - t))
        row = by_t[t]
    tiles = []
    for e in row['dets']:
        bb = e.get('bbox')
        if not bb or len(bb) < 4:
            continue
        x0 = int(bb[0] * VW); x1 = int(bb[2] * VW)
        y0 = int(bb[1] * VH); y1 = int(bb[3] * VH)
        pad = 12
        x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
        x1 = min(VW, x1 + pad); y1 = min(VH, y1 + pad)
        crop = fr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        # 统一放大到高 360
        sc = 360.0 / crop.shape[0]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * sc)), 360),
                          interpolation=cv2.INTER_CUBIC)
        cv2.putText(crop, '#%d' % e['id'], (6, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 255), 2)
        tiles.append(crop)
    if not tiles:
        print('t=%.2f 没有检测' % T)
        continue
    hmax = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 8,
                                cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in tiles]
    sheet = np.hstack(tiles)
    fn = out_dir / ('players_%s_t%03d.png' % (VAR, int(T)))
    cv2.imwrite(str(fn), sheet)
    print('写出 %s  t=%s  %d 人  原始框高 %s'
          % (fn.name, t, len(tiles),
             [int((e['bbox'][3] - e['bbox'][1]) * VH) for e in row['dets'] if e.get('bbox')]))
    # 同时存一张整帧缩略图
    small = cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_dir / ('frame_%s_t%03d.png' % (VAR, int(T)))), small)

cap.release()
