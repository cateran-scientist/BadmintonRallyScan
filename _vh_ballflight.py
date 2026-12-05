# -*- coding: utf-8 -*-
"""探路：用「离人体较远的高速细长小目标」当『球在飞』信号。
球拍贴着人（距离小）会被排除；球在空中/落地前离人远，落地后消失。
先看 2 个球落（12.16 / 43.67）前后信号是否按预期变化。"""
import subprocess

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
W, H, FPS = 960, 540, 30.0


def profile(t_land, span=3.0):
    t0, t1 = t_land - span, t_land + span
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.2f' % t0, '-t', '%.2f' % (t1 - t0),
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
    yy, xx = np.mgrid[0:H, 0:W]
    Y, X = yy / H, xx / W
    court = (Y > .10) & (Y < .995) & (X > .02) & (X < .98)
    print('\n=== 球落 %.2f ===' % t_land)
    print('  t    n_body  n_iso  maxlen  iso_lens')
    for i in range(1, len(frames)):
        cur = cv2.GaussianBlur(frames[i], (3, 3), 0)
        old = cv2.GaussianBlur(frames[i - 1], (3, 3), 0)
        d = cv2.absdiff(cur, old)
        m = ((d > 30) & court).astype(np.uint8)
        n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
        body = np.zeros((H, W), np.uint8)
        small = []
        for j in range(1, n):
            a = int(st[j, cv2.CC_STAT_AREA])
            if a > 250:
                body[lab == j] = 1
            elif a >= 6:
                small.append(j)
        if not len(small):
            if i % 6 == 0:
                print('%6.2f  %4d    %2d    %3d' % (t0 + i / FPS, int((st[1:, cv2.CC_STAT_AREA] > 250).sum()), 0, 0))
            continue
        inv = (body == 0).astype(np.uint8)
        dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
        lens = []
        for j in small:
            x, y = cen[j]
            if dist[int(min(H - 1, y)), int(min(W - 1, x))] < 25:
                continue
            cnts = cv2.findContours((lab == j).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if not cnts:
                continue
            (rc, (rw, rh), ang) = cv2.minAreaRect(cnts[0])
            ln, wd = max(rw, rh), max(1.0, min(rw, rh))
            if ln >= 12 and ln / wd >= 2.0:
                lens.append(int(ln))
        if i % 6 == 0:
            print('%6.2f  %4d    %2d    %3d   %s' %
                  (t0 + i / FPS, int((st[1:, cv2.CC_STAT_AREA] > 250).sum()), len(lens),
                   max(lens) if lens else 0, ' '.join(map(str, sorted(lens, reverse=True)[:4]))))


profile(12.16)
profile(43.67)
