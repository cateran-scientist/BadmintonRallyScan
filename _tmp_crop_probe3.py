# -*- coding: utf-8 -*-
"""只读对照 v3：「同帧框重合」时，只把**互相重合的那一簇**并成一个大框送 640 精修，
再按交并比把候选一对一还给簇内每个源框；不重合的单人仍走现役 256 裁图。
和现役 A（每个第一步框各裁 256、取 best）比：去重后的框数、框交并比、脚点差、漏人、融合。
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


def yov(a, b):
    ha, hb = a[3] - a[1], b[3] - b[1]
    o = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return o / max(1e-6, min(ha, hb))


def gt_of(fi):
    if fi < 0 or fi >= len(gts):
        return []
    return [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], d['who'])
            for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]


def foot(b, kp_norm):
    kp = [[q[0] * W, q[1] * H, q[2]] for q in kp_norm] if kp_norm else None
    return P._foot_pt_est(list(b), kp)


def score_set(S, gtboxes):
    res = []
    fused = 0
    for gb, who in gtboxes:
        if not S:
            res.append((names[who], 0.0, None, 0))
            continue
        j = max(range(len(S)), key=lambda k: iou(S[k]['bbox'], gb))
        v = iou(S[j]['bbox'], gb)
        fx, fy = foot(S[j]['bbox'], S[j]['kpts'])
        gx, gy = foot(gb, None)
        # 这个输出框同时盖住几个真人的框（>0.3）
        cov = sum(1 for g2, _ in gtboxes if iou(S[j]['bbox'], g2) > 0.3)
        fused += cov >= 2
        res.append((names[who], round(v, 3), round(math.hypot(fx - gx, fy - gy), 1), cov))
    return res, fused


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

        def one_256(b):
            c, cx, cy = crop_of(b)
            its, _ = pose256.infer(c)
            if not its:
                return None
            cw = c.shape[1]
            best = max(its, key=lambda z: z[1] - 0.002 * (
                abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
            nb = [(best[0][0] + cx) / sx, (best[0][1] + cy) / sy,
                  (best[0][2] + cx) / sx, (best[0][3] + cy) / sy]
            kp = [[(q[0] + cx) / VID_W, (q[1] + cy) / VID_H, q[2]] for q in best[2]]
            return {'bbox': nb, 'score': best[1], 'kpts': kp}

        # A：现役，每个源框一张 256
        A = [one_256(p['bbox']) for p in base]
        A = [a for a in A if a]

        # 重合簇（互相 IoU>=0.15 或 高度方向重叠>=0.7）
        n = len(base)
        par = list(range(n))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                bi, bj = base[i]['bbox'], base[j]['bbox']
                if iou(bi, bj) >= 0.15 or (yov(bi, bj) >= 0.7 and yov(bi, bj) > 0):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        par[ri] = rj
        comp = {}
        for i in range(n):
            comp.setdefault(find(i), []).append(i)

        # B：重合簇用并集大框 640 一次
        B = []
        n_cluster = 0
        for root, idxs in comp.items():
            if len(idxs) < 2:
                r = one_256(base[idxs[0]]['bbox'])
                if r:
                    B.append(r)
                continue
            n_cluster += 1
            bs = [base[k]['bbox'] for k in idxs]
            ub = [min(x[0] for x in bs), min(x[1] for x in bs),
                  max(x[2] for x in bs), max(x[3] for x in bs)]
            c, cx, cy = crop_of(ub, expand=1.06)
            its, _ = pose640.infer(c)
            cands = []
            for z in its:
                nb = [(z[0][0] + cx) / sx, (z[0][1] + cy) / sy,
                      (z[0][2] + cx) / sx, (z[0][3] + cy) / sy]
                kp = [[(q[0] + cx) / VID_W, (q[1] + cy) / VID_H, q[2]] for q in z[2]]
                cands.append({'bbox': nb, 'score': z[1], 'kpts': kp})
            # 一对一还给簇内每个源框：按交并比从大到小贪心
            pairs = []
            for a_i, k in enumerate(idxs):
                for c_i in range(len(cands)):
                    v = iou(base[k]['bbox'], cands[c_i]['bbox'])
                    if v > 0.1:
                        pairs.append((v, a_i, c_i))
            pairs.sort(reverse=True)
            got = {}
            used = set()
            for v, a_i, c_i in pairs:
                if a_i in got or c_i in used:
                    continue
                got[a_i] = cands[c_i]
                used.add(c_i)
            # 没配上的源框退回单框 256
            for a_i, k in enumerate(idxs):
                if a_i in got:
                    B.append(got[a_i])
                else:
                    r = one_256(base[k]['bbox'])
                    if r:
                        B.append(r)

        def dedup(S):
            ps = [{'bbox': [q['bbox'][0] / W, q['bbox'][1] / H, q['bbox'][2] / W, q['bbox'][3] / H],
                   'score': float(q['score']),
                   'kpts': [[float(k[0]), float(k[1]), float(k[2])] for k in q['kpts']]}
                  for q in S]
            keep, killed = P._dedup_skel(ps)
            px = [{'bbox': [q['bbox'][0] * W, q['bbox'][1] * H, q['bbox'][2] * W, q['bbox'][3] * H],
                   'score': q['score'], 'kpts': q['kpts']} for q in keep]
            return px

        A2, B2 = dedup(A), dedup(B)
        sA, fA = score_set(A, gt)
        sA2, fA2 = score_set(A2, gt)
        sB, fB = score_set(B, gt)
        sB2, fB2 = score_set(B2, gt)
        rows.append({'t': round(fi / FPS, 2), 'nbase': n, 'ngt': len(gt), 'ncl': n_cluster,
                     'nA': len(A), 'nA2': len(A2), 'nB': len(B), 'nB2': len(B2),
                     'fA2': fA2, 'fB2': fB2,
                     'A': sA, 'A2': sA2, 'B': sB, 'B2': sB2})
        if fi % 30 == 0:
            print('t=%.2f base=%d gt=%d cl=%d nA2=%d nB2=%d fused A/B=%d/%d' %
                  (fi / FPS, n, len(gt), n_cluster, len(A2), len(B2), fA2, fB2), flush=True)
cap.release()

with open('P:/tracknet/_tmp_crop_probe3_out.json', 'w', encoding='utf-8') as f:
    json.dump(rows, f, ensure_ascii=False, indent=1, default=float)

sel = [r for r in rows if r['ncl'] > 0]
print('\n有重合簇的帧 %d（共 %d 帧）' % (len(sel), len(rows)))
for tag in ('A2', 'B2'):
    iv, fd, miss, extra, fused, lowio = [], [], 0, 0, 0, 0
    for r in sel:
        fused += r['f' + tag]
        for nm, i, d, cov in r[tag]:
            if i < 0.3:
                miss += 1
            if i < 0.5:
                lowio += 1
            iv.append(i)
            if d is not None:
                fd.append(d)
        extra += max(0, r['n' + tag] - r['ngt'])
    iv.sort(); fd.sort()
    med = lambda x: x[len(x) // 2] if x else float('nan')
    ntot = sum(r['ngt'] for r in sel)
    print('%s：真人 %d 个 | 框交并比 中位 %.3f（<0.5 的 %d 个）| 脚点差 中位 %.1f px | '
          '漏人(IoU<0.3) %d | 多出框 %d | 融合框 %d'
          % (tag, ntot, med(iv), lowio, med(fd), miss, extra, fused))
