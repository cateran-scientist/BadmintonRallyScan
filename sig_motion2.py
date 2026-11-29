# -*- coding: utf-8 -*-
"""多区域运动量：全场 / 左右球员区 / 网上空域

目的：把"自己球场在打球"和"邻场击球声 + 球员散步"分开。
"""
import os
import subprocess

import cv2
import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VIDEO = r'P:\tracknet\clip10m.mp4'
OUT = r'P:\tracknet\sig\motion2.csv'
FPS, W, H = 10.0, 640, 360
LAG = 0.3
THR = 20
MINAREA = 20

POLY = np.array([[0.345, 0.50], [0.885, 0.50], [0.945, 1.0], [0.345, 1.0]], np.float32)
AIR = np.array([[0.30, 0.24], [0.95, 0.24], [0.95, 0.52], [0.30, 0.52]], np.float32)
LEFT = np.array([[0.30, 0.42], [0.63, 0.42], [0.63, 0.99], [0.30, 0.99]], np.float32)
RIGHT = np.array([[0.62, 0.42], [0.96, 0.42], [0.96, 0.99], [0.62, 0.99]], np.float32)


def mask_of(poly):
    px = np.round(poly * np.array([W, H])).astype(np.int32)
    m = np.zeros((H, W), np.uint8)
    cv2.fillPoly(m, [px], 255)
    return m


def main():
    masks = {k: mask_of(p) for k, p in
             (('court', POLY), ('air', AIR), ('left', LEFT), ('right', RIGHT))}
    areas = {k: float((m > 0).sum()) for k, m in masks.items()}
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', VIDEO,
           '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
           '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    fsz = W * H
    buffers = []
    lag = int(round(LAG * FPS))
    kern = np.ones((3, 3), np.uint8)
    rows = []
    i = 0
    prev_frames = {}
    means = []
    while True:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz:
            break
        fr = np.frombuffer(buf, np.uint8).reshape(H, W)
        mean_in = float(fr[masks['court'] > 0].mean())
        means.append(mean_in)
        key = i
        prev_frames[key] = fr.copy()
        if i >= lag:
            old = prev_frames[i - lag]
            gain = float(np.median(means[:i + 1])) / max(1.0, mean_in)
            cur = cv2.convertScaleAbs(fr, alpha=gain)
            old = cv2.convertScaleAbs(old, alpha=float(np.median(means[:i + 1])) /
                                      max(1.0, means[i - lag]))
            d = cv2.absdiff(cur, old)
            vals = {}
            for name, m in masks.items():
                mm = ((d > THR) & (m > 0)).astype(np.uint8)
                mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, kern)
                n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
                good = 0
                if n > 1:
                    ar = st[1:, cv2.CC_STAT_AREA]
                    good = int(ar[ar >= MINAREA].sum())
                vals[name] = good / areas[name]
            rows.append((i / FPS, vals['court'], vals['air'], vals['left'], vals['right']))
            del prev_frames[i - lag]
        i += 1
    p.stdout.close()
    p.wait()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', encoding='utf-8') as f:
        f.write('t,court,air,left,right\n')
        for r in rows:
            f.write('%.2f,%.5f,%.5f,%.5f,%.5f\n' % r)
    print('wrote', OUT, len(rows))


if __name__ == '__main__':
    main()
