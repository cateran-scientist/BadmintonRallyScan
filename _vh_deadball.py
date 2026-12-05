# -*- coding: utf-8 -*-
"""测「落地静止球」：地板区域里的白色小斑块，比较落地前后，找新增且持续存在的小点。
全分辨率处理。用法: python _vh_deadball.py 12.16 [43.67 ...]"""
import subprocess
import sys

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
W, H, FPS = 1920, 1080, 30.0
VIDEO = r'P:\tracknet\annot.mp4'


def frames(t0, t1, step=1):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % t0, '-t', '%.3f' % (t1 - t0),
           '-i', VIDEO, '-vf', 'fps=%g' % (FPS / step), '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    fsz = W * H * 3
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        yield np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()
    p.stdout.close()
    p.wait()


def white_blobs(bgr, floor_only=True):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white = (s < 75) & (v > 140)
    if floor_only:
        # 地板：绿色或绿色被白线切开的区域，用下半幅 + 非绿色也允许（白线/影子）
        yy = np.arange(H)[:, None]
        white &= (yy > 0.42 * H) & (yy < 0.99 * H)
    m = white.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for j in range(1, n):
        a = int(st[j, cv2.CC_STAT_AREA])
        w = int(st[j, cv2.CC_STAT_WIDTH]); hh = int(st[j, cv2.CC_STAT_HEIGHT])
        if a < 20 or a > 600 or w > 45 or hh > 45:
            continue
        out.append((float(cen[j][0]), float(cen[j][1]), a, w, hh))
    return out


def probe(t_land):
    print('\n=== 球落 %.2f ===' % t_land)
    # 背景：落地前 -4s 到 -1s 的 12 帧中值
    pre = list(frames(t_land - 4.0, t_land - 1.0, step=15))
    bg = np.median(np.stack(pre), axis=0).astype(np.uint8)
    bgb = white_blobs(bg)
    print('  背景里已有白斑 %d 个（用于排除固定标记）' % len(bgb))
    seq = list(frames(t_land - 0.8, t_land + 2.2, step=3))  # 10fps
    for k, fr in enumerate(seq):
        t = t_land - 0.8 + k * 0.1
        blobs = white_blobs(fr)
        # 只保留与背景白斑不重合的（新增）
        new = []
        for (x, y, a, w, hh) in blobs:
            dup = False
            for (bx, by, ba, bw, bh) in bgb:
                if abs(bx - x) < 25 and abs(by - y) < 25:
                    dup = True
                    break
            if not dup:
                new.append((x, y, a, w, hh))
        new.sort(key=lambda c: -c[2])
        if k % 3 == 0:
            s = ' | '.join('(%.0f,%.0f) a%d %dx%d' % c for c in new[:5])
            print('  t=%6.2f 新增%2d  %s' % (t, len(new), s))


if __name__ == '__main__':
    for a in (sys.argv[1:] or ['12.16']):
        probe(float(a))
