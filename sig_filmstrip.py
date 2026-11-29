# -*- coding: utf-8 -*-
"""连续抽帧胶片，人工判断某段是否真在打球"""
import subprocess
import sys

import cv2
import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VIDEO = r'P:\tracknet\clip10m.mp4'
TMP = r'P:\tracknet\sig\_g.jpg'

start, dur, step = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
out = sys.argv[4]
ts = np.arange(start, start + dur + 1e-6, step)
tiles = []
for t in ts:
    subprocess.run([FFMPEG, '-y', '-hide_banner', '-loglevel', 'error',
                    '-ss', str(t), '-i', VIDEO, '-frames:v', '1',
                    '-vf', 'scale=360:203', TMP], check=True)
    im = cv2.imread(TMP)
    cv2.rectangle(im, (0, 0), (86, 18), (0, 0, 0), -1)
    cv2.putText(im, '%.1fs' % t, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    tiles.append(im)
rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
wmax = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
sheet = np.vstack(rows)
cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print('wrote', out, sheet.shape)
