# -*- coding: utf-8 -*-
"""可行性：在 12.16s 球落前后，用「亮小点 + 背景差」能不能把羽毛球连续找出来。
只打印每帧前几个候选（位置按画面比例），人工看轨迹是否连贯。"""
import subprocess

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
W, H, FPS = 960, 540, 30.0
T0, T1 = 11.2, 12.8

cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.2f' % T0, '-t', '%.2f' % (T1 - T0),
       '-i', 'annot.mp4', '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
       '-f', 'rawvideo', '-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
fsz = W * H
frames = []
while True:
    raw = p.stdout.read(fsz)
    if len(raw) < fsz:
        break
    frames.append(np.frombuffer(raw, np.uint8).reshape(H, W).copy())
p.stdout.close()
p.wait()
F = np.stack(frames)
bg = np.median(F, axis=0).astype(np.uint8)
court = np.zeros((H, W), np.uint8)
poly = np.array([[.02, .10], [.99, .10], [.99, .99], [.02, .99]], np.float32)
poly *= [W, H]
cv2.fillPoly(court, [poly.astype(np.int32)], 255)
court = court > 0
print('frames', len(F))
for i in range(0, len(F), 3):
    fr = F[i]
    d = cv2.absdiff(fr, bg)
    m = ((d > 30) & (fr > 145) & court).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    cand = []
    for j in range(1, n):
        a = int(st[j, cv2.CC_STAT_AREA])
        if 3 <= a <= 250:
            x, y = cen[j]
            cand.append((float(fr[lab == j].mean()), a, x / W, y / H))
    cand.sort(reverse=True)
    top = ' | '.join('v%.0f a%d (%.2f,%.2f)' % c for c in cand[:4])
    print('%6.2f n=%2d %s' % (T0 + i / FPS, len(cand), top))
