# -*- coding: utf-8 -*-
"""手臂掩膜审计图：管子到底罩住了什么（2026-12-10 00:3x）

用户第 2 条反驳：「你能得到手臂的掩膜吗？你怎么抠出手臂？抠不好就会被躯干污染」
—— 现在的手臂掩膜**不是抠出来的**，是「肘—腕两点连线 + 固定半宽 0.09×框宽」的胶囊。
本图每行两格：左=原图上画管子（绿=上臂、青=前臂、品红=躯干四边形），
右=只保留这三类管子里的像素（其余涂黑），一眼看出「袖子/皮肤/背景」各占多少。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, 'P:/tracknet')
import _t_chroma_lab3 as L3

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'

FONT_T = ImageFont.truetype(FB, 26)
FONT_H = ImageFont.truetype(FB, 16)
FONT_L = ImageFont.truetype(F, 14)

z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, MA3, CN = z['meta'], z['na'], z['ma3'], z['cn']
NAMES = [str(x) for x in z['names']]
I = {nm: j for j, nm in enumerate(NAMES)}
frame_i = META[:, 0].astype(int); tid_i = META[:, 1].astype(int); who_i = META[:, 3].astype(int)
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']

TARGET = sys.argv[1] if len(sys.argv) > 1 else '吴'
WHO = [w for w in set(who_i.tolist()) if HN[w] == TARGET][0]

# 挑 4 帧：前臂 a 最小 / 最大 / 两个中段
sel = np.where(who_i == WHO)[0]
va = MA3[sel][:, [I['farm%s%d' % (s, j)] for s in 'LR' for j in range(3)], 1]
score = np.nanmean(np.where(NA[sel][:, [I['farm%s%d' % (s, j)] for s in 'LR' for j in range(3)]] > 0, va, np.nan), 1)
order = np.argsort(score)
cand = [order[0], order[len(order) // 3], order[2 * len(order) // 3], order[-1]]
FR = []
for k in cand:
    n = int(frame_i[sel[k]])
    if n not in FR:
        FR.append(n)
print('选中帧', FR)

sess = ort.InferenceSession(str(ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx'),
                            providers=['CPUExecutionProvider'])
iname = sess.get_inputs()[0].name
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
MAXF = max(FR)
TILES = []
for n in FR:
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    if not ok:
        print('读帧失败', n); continue
    ids = set(tid_i[(frame_i == n) & (who_i == WHO)].tolist())
    e = None
    for x in ROWS[n]['dets']:
        if x['id'] in ids:
            e = x; break
    if e is None:
        print('找不到检测', n); continue
    bb = e['bbox']
    bw = (bb[2] - bb[0]) * VW; bh = (bb[3] - bb[1]) * VH
    cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
    side = max(bw, bh) * 1.25
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
    crop = fr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]

    inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
    outs = sess.run(None, {iname: inp[None, ...]})
    raw = np.asarray(outs[2]).reshape(256, 256).astype(np.float32)
    if raw.min() < -0.5 or raw.max() > 1.5:
        raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60)))
    mk = cv2.resize(raw, (cw, ch), interpolation=cv2.INTER_LINEAR) > 0.5

    mf = L3.seg_masks(e, x0, y0, cw, ch)
    if not mf:
        continue
    uarm = np.zeros((ch, cw), bool); farm = np.zeros((ch, cw), bool); tor = np.zeros((ch, cw), bool)
    for j in range(3):
        for s in 'LR':
            uarm |= mf.get('uarm%s%d' % (s, j), np.zeros((ch, cw), bool))
            farm |= mf.get('farm%s%d' % (s, j), np.zeros((ch, cw), bool))
    for j in range(4):
        tor |= mf.get('torso%d' % j, np.zeros((ch, cw), bool))

    left = crop.copy()
    for m, col in ((tor, (255, 0, 255)), (uarm, (0, 255, 0)), (farm, (255, 255, 0))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(left, cs, -1, col, 1)
    right = np.zeros_like(crop)
    right[uarm] = crop[uarm]
    right[farm & ~uarm] = crop[farm & ~uarm]
    for m, col in ((tor, (255, 0, 255)), (uarm, (0, 255, 0)), (farm, (255, 255, 0))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(right, cs, -1, col, 1)

    # 数值
    kk = np.where((frame_i == n) & (who_i == WHO))[0]
    kk = [k for k in kk if int(tid_i[k]) == int(e['id'])]
    txt = ''
    if kk:
        k = kk[0]
        g = lambda nm: '(%5.1f,%5.1f,%5.1f)' % tuple(MA3[k, I[nm]]) if NA[k, I[nm]] > 0 else '—'
        txt = '上臂 %s  前臂 %s  躯干 %s' % (g('uarmL0'), g('farmL0'), g('torso0'))
    TILES.append((n, left, right, txt, int(uarm.sum()), int(farm.sum())))

cap.release()
print('完成 %d 帧' % len(TILES))

TH = 330
TW = int(TH * TILES[0][1].shape[1] / TILES[0][1].shape[0]) if TILES else 240
GAP = 10
W = 40 + len(TILES) * (2 * TW + GAP) + 20
H = 60 + 2 * TH + 46
canvas = Image.new('RGB', (W, H), (24, 24, 26))
d = ImageDraw.Draw(canvas)
d.text((24, 14), '%s：手臂掩膜审计（绿=上臂管子 青=前臂管子 品红=躯干四边形）' % TARGET, font=FONT_T, fill=(235, 235, 235))
for i, (n, left, right, txt, nu, nf) in enumerate(TILES):
    xg = 24 + i * (2 * TW + GAP)
    for k, im in enumerate((left, right)):
        im2 = cv2.resize(im, (TW, TH), interpolation=cv2.INTER_AREA)
        canvas.paste(Image.fromarray(cv2.cvtColor(im2, cv2.COLOR_BGR2RGB)), (xg + k * TW, 56))
        d.text((xg + k * TW + 4, 56 + TH + 2),
               '原图 + 管子' if k == 0 else '只留管子内像素',
               font=FONT_L, fill=(150, 195, 235) if k == 0 else (180, 180, 180))
    d.text((xg, H - 18), '%d 帧  %s' % (n, txt), font=FONT_L, fill=(190, 190, 190))
out = ROOT / 'sig' / ('seg_arm_audit_%s.png' % TARGET)
canvas.save(out)
print('已写', out)
