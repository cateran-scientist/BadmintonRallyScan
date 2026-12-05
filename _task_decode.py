# -*- coding: utf-8 -*-
"""重新解码 annot.mp4 前 240s：逐帧近场运动量 + 16x9 网格能量，存 sig/scene.npz
（旧 sig/mot_near.npy 有空洞，不能用于逐帧时间形状分析）"""
import subprocess

import numpy as np
import cv2

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VIDEO = 'annot.mp4'
FPS, W, H = 10.0, 640, 360
LAG, THR = 3, 20
T1 = 240.0
GX, GY = 16, 9

NEAR = np.zeros((H, W), np.uint8)
px = np.round(np.array([[0.150, 0.635], [0.950, 0.635], [0.980, 1.0], [0.120, 1.0]]) *
              np.array([W, H])).astype(np.int32)
cv2.fillPoly(NEAR, [px], 255)
near_area = float((NEAR > 0).sum())

cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '0', '-t', '%.1f' % T1,
       '-i', VIDEO, '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
       '-f', 'rawvideo', '-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
fsz = W * H
buf, means = [], []
grids, near = [], []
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
    if len(buf) > LAG:
        old, om = buf.pop(0)
        med = float(np.median(means))
        cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
        oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
        d = cv2.absdiff(cur, oldc)
        m = (d > THR).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        g = m.reshape(GY, H // GY, GX, W // GX).sum(axis=(1, 3)) / (H // GY * W // GX)
        grids.append(g.astype(np.float32))
        nm = ((m > 0) & (NEAR > 0)).astype(np.uint8)
        n2, lab, stt, _ = cv2.connectedComponentsWithStats(nm, 8)
        s = int(stt[1:, cv2.CC_STAT_AREA][stt[1:, cv2.CC_STAT_AREA] >= 20].sum()) if n2 > 1 else 0
        near.append(s / near_area)
        i += 1
p.stdout.close()
p.wait()
grids = np.array(grids)
near = np.array(near, np.float32)
print('帧数 %d = %.1fs' % (len(grids), len(grids) / FPS))
np.savez_compressed('sig/scene.npz', grids=grids, near=near, fps=FPS)
print('saved sig/scene.npz  near p50/p90 %.3f/%.3f' %
      (np.percentile(near, 50), np.percentile(near, 90)))
