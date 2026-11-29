# -*- coding: utf-8 -*-
"""比较不同帧差阈值下的运动量：走路 vs 打球"""
import subprocess
import sys

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = r'P:\tracknet\annot.mp4'
W, H, FPS, LAG = 640, 360, 10.0, 0.3
POLY = np.array([[0.345, 0.50], [0.885, 0.50], [0.945, 1.0], [0.345, 1.0]], np.float32)


def run(a, b):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a, '-t', '%.3f' % (b - a),
           '-i', VID, '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
           '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    m = np.zeros((H, W), np.uint8)
    px = np.round(POLY * np.array([W, H])).astype(np.int32)
    cv2.fillPoly(m, [px], 255)
    area = float((m > 0).sum())
    buf = []
    means = []
    lag = int(round(LAG * FPS))
    i = 0
    rows = []
    fsz = W * H
    k = np.ones((3, 3), np.uint8)
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        fr = np.frombuffer(raw, np.uint8).reshape(H, W)
        mi = float(fr[m > 0].mean())
        means.append(mi)
        if len(means) > 300:
            means.pop(0)
        buf.append((fr.copy(), mi))
        if len(buf) > lag:
            old, om = buf.pop(0)
            med = float(np.median(means))
            cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
            old = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
            d = cv2.absdiff(cur, old)
            vals = []
            for th in (20, 40, 60, 80):
                mm = ((d > th) & (m > 0)).astype(np.uint8)
                mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, k)
                n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
                s = 0
                if n > 1:
                    ar = st[1:, cv2.CC_STAT_AREA]
                    s = int(ar[ar >= 20].sum())
                vals.append(s / area)
            rows.append((a + i / FPS, vals))
        i += 1
    p.stdout.close()
    p.wait()
    return rows


if __name__ == '__main__':
    a, b = float(sys.argv[1]), float(sys.argv[2])
    for t, v in run(a, b):
        print('%7.2f  ' % t + '  '.join('%.4f' % x for x in v))
