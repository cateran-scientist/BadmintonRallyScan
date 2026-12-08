# -*- coding: utf-8 -*-
"""补充诊断：亮度（L）里还有没有身份信息？（只跑几段，不落盘）

动机：残余最难的一对 #1(郭) vs #3(梁) 上衣/鞋几乎同色，只有短裤不同（深藏青 vs 黑）——
两个都是「暗」色，色度 a,b 都接近 0，**色度天然分不开**。看看**相对亮度**（逐帧扣掉
本帧人物整体亮度，抵消远近/照明）能不能分开；用同人对照（cici #28 vs #43）看它的稳定性。
"""
import json, math
from pathlib import Path
import numpy as np
import cv2

exec(open('P:/tracknet/_t_chroma_idlab_stats.py', encoding='utf-8').read().split("# ---------------- 人标")[0])
ROWS = json.load(open('P:/tracknet/sig/pose_tracks_ylp640_256.json', encoding='utf-8'))['rows']

ROOT = Path('P:/tracknet')
WATCH = [(1, 0, 556), (3, 0, 311), (28, 2997, 3025), (43, 5084, 5099), (19, 1422, 1474), (21, 2433, 2541)]
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
acc = {}
for f in range(0, 330):
    ok, fr = cap.read()
    if not ok: break
    lst = []
    for e in ROWS[f]['dets']:
        lst.append(e)
    if not lst: continue
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    H, W = lab.shape[:2]
    # 本帧「人物整体亮度参考」= 所有检测掩膜内 L 的中位
    allvals = []
    per = {}
    for e in lst:
        bb = e['bbox']
        x0 = max(0, int((bb[0] - 0.06) * W)); x1 = min(W, int((bb[2] + 0.06) * W) + 1)
        y0 = max(0, int((bb[1] - 0.06) * H)); y1 = min(H, int((bb[3] + 0.06) * H) + 1)
        if x1 - x0 < 8 or y1 - y0 < 16: continue
        crop = lab[y0:y1, x0:x1]
        mf = seg_masks(e, x0, y0, crop.shape[1], crop.shape[0])
        if not mf: continue
        L = crop[:, :, 0].astype(np.float32)
        vals = {}
        for nm, m in mf.items():
            if m.sum() >= 8:
                vals[nm] = float(np.median(L[m]))
        if not vals: continue
        per[e['id']] = vals
        allvals += list(vals.values())
    if not per or not allvals: continue
    ref = float(np.median(allvals))
    for tid, vals in per.items():
        for nm, L in vals.items():
            acc.setdefault((tid, nm), []).append(L - ref)
cap.release()

KEYSEG = ['torso0', 'torso2', 'torso3', 'uarmL1', 'uarmR1', 'thighL0', 'thighR0', 'thighL2', 'shinL1', 'footL0', 'footR0']
print('相对亮度 Lrel = 该段 L 中位 − 本帧所有人物段 L 中位（抵消远近/照明）')
print('%-8s %s' % ('段', ''.join('%14s' % ('#%d' % t) for t in (1, 3, 28, 43, 19, 21))))
for nm in KEYSEG:
    row = []
    for t in (1, 3, 28, 43, 19, 21):
        v = np.array(acc.get((t, nm), []))
        row.append('%14s' % ('%.1f±%.1f' % (np.median(v), np.percentile(v, 75) - np.percentile(v, 25)) if len(v) >= 10 else '—'))
    print('%-8s %s' % (nm, ''.join(row)))
print('\n判据：两段的 Lrel 差（各自中位之差）与「同人自身的四分位距」比较。')
for nm in KEYSEG:
    g = np.array(acc.get((1, nm), [])); l = np.array(acc.get((3, nm), []))
    if len(g) >= 10 and len(l) >= 10:
        iqr = max(np.percentile(g, 75) - np.percentile(g, 25), np.percentile(l, 75) - np.percentile(l, 25))
        print('  %-8s 郭−梁 = %6.1f   IQR(两人) ≈ %4.1f   ⇒ %s'
              % (nm, np.median(g) - np.median(l), iqr,
                 '可分' if abs(np.median(g) - np.median(l)) > 2 * iqr else '仍重叠'))
