# -*- coding: utf-8 -*-
"""击球画面 第 2 轮：用原始 30fps 画面提取更细的动作特征（只读视频，不改生产代码）。
产出 sig/vh_feats.npz（逐帧特征），供 _vh3.py 做可分性/峰值评估。
"""
import subprocess
from collections import deque

import cv2
import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VIDEO = 'annot.mp4'
FPS, W, H = 30.0, 640, 360
T1 = 176.0
LAG, THR = 2, 18
GX, GY = 32, 18

cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '0', '-t', '%.1f' % T1,
       '-i', VIDEO, '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
       '-f', 'rawvideo', '-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 9)
fsz = W * H

# ---- 区域 mask（按画面比例，640x360）----
yy, xx = np.mgrid[0:H, 0:W]
Y, X = yy / H, xx / W
COURT = (Y > 0.10) & (Y < 0.995) & (X > 0.02) & (X < 0.98)
MID = COURT & (Y > 0.40) & (Y < 0.86)          # 腰以上动作带（含远端球员上半身）
NEAR_MID = COURT & (Y > 0.52) & (Y < 0.86)     # 近端球员上半身
FAR_MID = COURT & (Y > 0.38) & (Y < 0.58)      # 远端球员上半身
FEET = COURT & (Y > 0.72)                      # 近端脚下/贴地
areas = {k: float(v.sum()) for k, v in
         (('court', COURT), ('mid', MID), ('nmid', NEAR_MID), ('fmid', FAR_MID), ('feet', FEET))}

flow_masks = {}
for k, m in (('mid', MID), ('nmid', NEAR_MID), ('fmid', FAR_MID)):
    flow_masks[k] = cv2.resize(m.astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST) > 0

# ---- 网格单元的中心落在哪个区域 ----
gid = np.clip((np.arange(GY)[:, None] * H // GY + H // GY // 2), 0, H - 1)
gid2 = np.clip((np.arange(GX)[None, :] * W // GX + W // GX // 2), 0, W - 1)
cy = np.repeat(gid, GX, axis=1) / H
cx = np.repeat(gid2, GY, axis=0) / W
cell_mid = (cy > 0.40) & (cy < 0.86)
cell_near = (cy > 0.52) & (cy < 0.86)

buf = deque(maxlen=LAG + 1)
means = deque(maxlen=300)
rows = []
i = 0
prev_small = None
while True:
    raw = p.stdout.read(fsz)
    if len(raw) < fsz:
        break
    fr = np.frombuffer(raw, np.uint8).reshape(H, W)
    mi = float(fr.mean())
    means.append(mi)
    buf.append((fr.copy(), mi))
    if len(buf) <= LAG:
        i += 1
        continue
    old, om = buf[0]
    med = float(np.median(means))
    cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
    oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
    d = cv2.absdiff(cur, oldc)
    m = (d > THR).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    strong = (d > 70).astype(np.uint8)          # 强边缘（快速运动/球拍拖影）
    strongm = cv2.morphologyEx(strong, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    cell = m.reshape(GY, H // GY, GX, W // GX).sum(axis=(1, 3)) / (H // GY * W // GX)
    cell = cell.astype(np.float32)

    # 光流（半分辨率）
    small = cv2.resize(fr, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    if prev_small is None:
        flow = None
        fmax = fp99 = ff20 = ff12 = 0.0
        fmax_mid = fmax_nmid = fmax_fmid = 0.0
        ff12_nmid = ff12_mid = 0.0
    else:
        flow = cv2.calcOpticalFlowFarneback(prev_small, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        fmax = float(mag.max())
        fp99 = float(np.percentile(mag, 99.9))
        ff20 = float((mag > 20).sum())
        ff12 = float((mag > 12).sum())
        vals = {}
        for k, mm in flow_masks.items():
            vals[k] = mag[mm]
        fmax_mid = float(vals['mid'].max())
        fmax_nmid = float(vals['nmid'].max())
        fmax_fmid = float(vals['fmid'].max())
        ff12_mid = float((vals['mid'] > 12).sum())
        ff12_nmid = float((vals['nmid'] > 12).sum())
    prev_small = small

    def frac(mm, area):
        return float(mm.sum()) / area

    feats = [
        frac(m & MID, areas['mid']),
        frac(m & NEAR_MID, areas['nmid']),
        frac(m & FAR_MID, areas['fmid']),
        frac(m & FEET, areas['feet']),
        frac(m & COURT, areas['court']),
        float((strongm & MID).sum()) / areas['mid'],
        float(cell.max()),
        float(np.sort(cell.ravel())[-3:].sum() / (cell.sum() + 1e-9)),
        float(cell[cell_mid].sum()),
        float(cell[cell_mid].max()),
        fmax, fp99, ff20, ff12, fmax_mid, fmax_nmid, fmax_fmid, ff12_mid, ff12_nmid,
        mi,
    ]
    rows.append(feats)
    i += 1
p.stdout.close()
p.wait()

NAMES = ['m_mid', 'm_nmid', 'm_fmid', 'm_feet', 'm_court', 'strong_mid',
         'cellmax', 'conc3', 'grid_mid_sum', 'grid_mid_max',
         'flow_max', 'flow_p999', 'flow_gt20', 'flow_gt12',
         'flow_max_mid', 'flow_max_nmid', 'flow_max_fmid', 'flow_gt12_mid', 'flow_gt12_nmid',
         'bright']
F = np.array(rows, np.float32)
np.savez_compressed('sig/vh_feats.npz', feats=F, names=np.array(NAMES), fps=FPS)
print('frames', F.shape, '= %.1fs' % (len(F) / FPS))
for j, n in enumerate(NAMES):
    v = F[:, j]
    print('  %-15s p50 %.4f p90 %.4f p99 %.4f max %.4f' %
          (n, np.percentile(v, 50), np.percentile(v, 90), np.percentile(v, 99), v.max()))
