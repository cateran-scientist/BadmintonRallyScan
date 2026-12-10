# -*- coding: utf-8 -*-
"""只读对照：两人框重合的帧上，
A 现役「每个第一步框单独裁图 256、取一个 best」  vs
B 提议「所有人并成一个大框、送 640 一次、取全部候选」
和人工框比：每个真人的框最像哪个、脚点差多少、有没有多出来的重复框。
"""
import json
import math

import cv2
import numpy as np

import pose_exp as P

T_SEGS = [(16.6, 18.4), (24.0, 24.8), (26.1, 27.5)]
W, H, FPS, VID_W, VID_H = P.W, P.H, P.FPS, P.VID_W, P.VID_H
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
names = GT['names']
gts = GT['frames']


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def gt_of(fi):
    if fi < 0 or fi >= len(gts):
        return []
    return [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], d['who'])
            for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]


def foot(b, kp_norm):
    kp = [[q[0] * W, q[1] * H, q[2]] for q in kp_norm] if kp_norm else None
    x, y = P._foot_pt_est([b[0], b[1], b[2], b[3]], kp)
    return x, y


pose640 = P.YoloPose(P.ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
pose256 = P.YoloPose(P.ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')

cap = cv2.VideoCapture(P.VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, T_SEGS[0][0] * 1000.0)
rows = []
for seg in T_SEGS:
    while True:
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if pos >= seg[1]:
            break
        ok, fr = cap.read()
        if not ok:
            break
        pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        fi = int(round(pos * FPS))
        small = P.to_640(fr)
        x0 = y0 = 0
        sub = small
        if P.DET[0]:
            a0, b0, a1, b1 = [int(v) for v in P.DET[0]]
            a0, b0 = max(0, a0), max(0, b0)
            a1, b1 = min(W, a1), min(H, b1)
            if a1 - a0 >= 32 and b1 - b0 >= 32:
                sub = small[b0:b1, a0:a1].copy()
            else:
                a0 = b0 = 0
        if P.DET[1] is not None and len(P.DET[1]) >= 3:
            m = np.zeros(sub.shape[:2], np.uint8)
            q = np.round(np.asarray(P.DET[1], np.float32) - np.float32([a0, b0])).astype(np.int32)
            cv2.fillPoly(m, [q], 255)
            sub[m == 0] = 114
        items, _ = pose640.infer(sub)
        base = []
        for b, s, kp in items:
            wb = [b[0] + a0, b[1] + b0, b[2] + a0, b[3] + b0]
            if wb[3] < H * 0.28:
                continue
            base.append({'bbox': wb, 'score': s})
        gt = gt_of(fi)
        if not base:
            continue

        def crop_of(b, expand=1.25):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            side = max(b[2] - b[0], b[3] - b[1]) * expand
            sx, sy = VID_W / W, VID_H / H
            X, Y, S = cx * sx, cy * sy, side * sx
            x1 = int(max(0, X - S / 2)); y1 = int(max(0, Y - S / 2))
            x2 = int(min(VID_W, X + S / 2)); y2 = int(min(VID_H, Y + S / 2))
            return fr[y1:y2, x1:x2], x1, y1

        sx, sy = VID_W / W, VID_H / H
        # A
        A = []
        for p in base:
            c, cx, cy = crop_of(p['bbox'])
            its, _ = pose256.infer(c)
            if not its:
                continue
            cw = c.shape[1]
            best = max(its, key=lambda z: z[1] - 0.002 * (
                abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
            nb = [(best[0][0] + cx) / sx, (best[0][1] + cy) / sy,
                  (best[0][2] + cx) / sx, (best[0][3] + cy) / sy]
            kp = [[(q[0] + cx) / VID_W, (q[1] + cy) / VID_H, q[2]] for q in best[2]]
            A.append({'bbox': nb, 'score': best[1], 'kpts': kp})
        # B
        maxiou = 0.0
        for i in range(len(base)):
            for j in range(i + 1, len(base)):
                maxiou = max(maxiou, iou(base[i]['bbox'], base[j]['bbox']))
        B = []
        if maxiou >= 0.2:
            xs0 = min(p['bbox'][0] for p in base); ys0 = min(p['bbox'][1] for p in base)
            xs1 = max(p['bbox'][2] for p in base); ys1 = max(p['bbox'][3] for p in base)
            c, cx, cy = crop_of([xs0, ys0, xs1, ys1], expand=1.1)
            its, _ = pose640.infer(c)
            for z in its:
                nb = [(z[0][0] + cx) / sx, (z[0][1] + cy) / sy,
                      (z[0][2] + cx) / sx, (z[0][3] + cy) / sy]
                kp = [[(q[0] + cx) / VID_W, (q[1] + cy) / VID_H, q[2]] for q in z[2]]
                B.append({'bbox': nb, 'score': z[1], 'kpts': kp})

        def score_set(S, tag):
            res = []
            for gb, who in gt:
                if not S:
                    res.append((names[who], 0.0, None))
                    continue
                j = max(range(len(S)), key=lambda k: iou(S[k]['bbox'], gb))
                v = iou(S[j]['bbox'], gb)
                fx, fy = foot(S[j]['bbox'], S[j]['kpts'])
                gx, gy = foot(gb, None)
                res.append((names[who], round(v, 3), round(math.hypot(fx - gx, fy - gy), 1)))
            return res

        def dedup(S):
            ps = [{'bbox': [q['bbox'][0] / W, q['bbox'][1] / H, q['bbox'][2] / W, q['bbox'][3] / H],
                   'score': float(q['score']),
                   'kpts': [[float(k[0]), float(k[1]), float(k[2])] for k in q['kpts']]}
                  for q in S]
            keep, killed = P._dedup_skel(ps)
            px = [{'bbox': [q['bbox'][0] * W, q['bbox'][1] * H, q['bbox'][2] * W, q['bbox'][3] * H],
                   'score': q['score'], 'kpts': q['kpts']} for q in keep]
            return px, killed

        A2, kA = dedup(A)
        B2, kB = dedup(B)
        rows.append({'t': round(fi / FPS, 2), 'nbase': len(base), 'maxiou': round(maxiou, 3),
                     'nA': len(A), 'nB': len(B), 'ngt': len(gt),
                     'nA2': len(A2), 'nB2': len(B2),
                     'kA': len(kA), 'kB': len(kB),
                     'A': score_set(A, 'A'), 'B': score_set(B, 'B'),
                     'A2': score_set(A2, 'A2'), 'B2': score_set(B2, 'B2')})
        if fi % 30 == 0:
            print('t=%.2f base=%d gt=%d nA=%d nB=%d maxiou=%.2f' %
                  (fi / FPS, len(base), len(gt), len(A), len(B), maxiou), flush=True)
cap.release()

with open('P:/tracknet/_tmp_crop_probe_out.json', 'w', encoding='utf-8') as f:
    json.dump(rows, f, ensure_ascii=False, indent=1, default=float)

# 汇总：只看确实有重合（B 被触发）的帧
sel = [r for r in rows if r['nB'] > 0]
print('\n重合帧 %d 帧（共 %d 帧）' % (len(sel), len(rows)))
for tag in ('A', 'A2', 'B', 'B2'):
    iv, fd, miss, extra = [], [], 0, 0
    for r in sel:
        for nm, i, d in r[tag]:
            if i <= 0.0:
                miss += 1
            iv.append(i)
            if d is not None:
                fd.append(d)
        extra += max(0, r['n' + tag] - r['ngt'])
    iv.sort(); fd.sort()
    med = lambda x: x[len(x) // 2] if x else float('nan')
    print('%s：框交并比 中位 %.3f  25%% %.3f  10%% %.3f  | 脚点差 中位 %s px  | 真人人均框数 %.2f（多出 %d）'
          % (tag, med(iv), iv[len(iv) // 4], iv[len(iv) // 10], med(fd),
             (r and sum(r['n' + tag] for r in sel) / max(1, sum(r['ngt'] for r in sel))),
             extra))
