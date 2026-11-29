# -*- coding: utf-8 -*-
"""重新计算近场运动量（排除远场球员）：两个多边形对比"""
import subprocess

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = r'P:\tracknet\annot.mp4'
W, H, FPS, LAG = 640, 360, 10.0, 0.3

POLYS = {
    'old': [[0.345, 0.50], [0.885, 0.50], [0.945, 1.0], [0.345, 1.0]],
    'near': [[0.150, 0.635], [0.950, 0.635], [0.980, 1.0], [0.120, 1.0]],
    'lower': [[0.200, 0.700], [0.930, 0.700], [0.960, 1.0], [0.170, 1.0]],
}


def main():
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-i', VID, '-vf',
           'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    masks, areas = {}, {}
    for k, poly in POLYS.items():
        m = np.zeros((H, W), np.uint8)
        px = np.round(np.array(poly, np.float32) * np.array([W, H])).astype(np.int32)
        cv2.fillPoly(m, [px], 255)
        masks[k] = m
        areas[k] = float((m > 0).sum())
    out = {k: [] for k in POLYS}
    buf, means = [], []
    lag = int(round(LAG * FPS))
    k3 = np.ones((3, 3), np.uint8)
    fsz = W * H
    i = 0
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        fr = np.frombuffer(raw, np.uint8).reshape(H, W)
        mi = float(fr.mean())
        means.append(mi)
        if len(means) > 300:
            means.pop(0)
        buf.append((fr.copy(), mi))
        if len(buf) > lag:
            old, om = buf.pop(0)
            med = float(np.median(means))
            cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
            oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
            d = cv2.absdiff(cur, oldc)
            for k, m in masks.items():
                mm = ((d > 20) & (m > 0)).astype(np.uint8)
                mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, k3)
                n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
                s = 0
                if n > 1:
                    ar = st[1:, cv2.CC_STAT_AREA]
                    s = int(ar[ar >= 20].sum())
                out[k].append(s / areas[k])
        i += 1
        if i % 600 == 0:
            print('frame', i, flush=True)
    p.stdout.close()
    p.wait()
    for k in POLYS:
        np.save('sig/mot_%s.npy' % k, np.array(out[k], np.float32))
        print(k, len(out[k]))


if __name__ == '__main__':
    main()
