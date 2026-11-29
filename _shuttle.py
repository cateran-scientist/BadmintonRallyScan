# -*- coding: utf-8 -*-
"""试验：小型高亮运动目标（羽毛球）计数"""
import subprocess
import sys

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = r'P:\tracknet\annot.mp4'
W, H, FPS = 640, 360, 10.0
POLY = np.array([[0.345, 0.44], [0.885, 0.44], [0.945, 1.0], [0.345, 1.0]], np.float32)


def run(a, b):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a, '-t', '%.3f' % (b - a),
           '-i', VID, '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
           '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    m = np.zeros((H, W), np.uint8)
    px = np.round(POLY * np.array([W, H])).astype(np.int32)
    cv2.fillPoly(m, [px], 255)
    prev = None
    i = 0
    out = []
    fsz = W * H
    while True:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(H, W)
        if prev is not None:
            d = cv2.absdiff(fr, prev)
            dd = ((d > 22) & (m > 0) & (fr > 105)).astype(np.uint8)
            n, lab, st, cent = cv2.connectedComponentsWithStats(dd, 8)
            small = 0
            area = 0
            if n > 1:
                for k in range(1, n):
                    ar = st[k, cv2.CC_STAT_AREA]
                    w, h = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
                    if 3 <= ar <= 60 and max(w, h) <= 14 and max(w, h) / max(1, min(w, h)) <= 4:
                        small += 1
                        area += ar
            out.append((a + i / FPS, small, area))
        prev = fr.copy()
        i += 1
    p.stdout.close()
    p.wait()
    return out


if __name__ == '__main__':
    a, b = float(sys.argv[1]), float(sys.argv[2])
    rows = run(a, b)
    for t, n, ar in rows:
        print('%7.2f n=%d area=%3d %s' % (t, n, ar, '#' * min(40, n * 3)))
