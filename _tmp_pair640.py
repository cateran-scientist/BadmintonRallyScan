# -*- coding: utf-8 -*-
"""只读对照 v5：**只在两个人确有重合（包含度>=0.2）时**，把这一对框的并集送 640 精修，
再把候选一对一还给这两个源框。不重合的框仍走现役 256。

重点看三件事：① 640 在并集框里能不能把两个人分开（候选数）；② 这 2 个人的框/脚点/关键点
比 256 好还是差；③ 每人实际占多少输入像素。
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
CONT_PAIR = 0.20


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def cont(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    m = min(aa, bb)
    return inter / m if m > 0 else 0.0


def gt_of(fi):
    if fi < 0 or fi >= len(gts):
        return []
    return [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], d['who'])
            for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]


def foot(b, kp_norm):
    kp = [[q[0] * W, q[1] * H, q[2]] for q in kp_norm] if kp_norm else None
    return P._foot_pt_est(list(b), kp)


def kp_ok(kp, thr=0.4):
    return sum(1 for q in kp if q[2] >= thr)


pose640 = P.YoloPose(P.ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
pose256 = P.YoloPose(P.ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')

cap = cv2.VideoCapture(P.VIDEO)
cap.set(cv2.CAP_PROP_POS_MSEC, T_SEGS[0][0] * 1000.0)
pairs = []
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
        if len(base) < 2:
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

        # 组对：包含度 >= 0.2，按包含度降序贪心，一个框只进一对
        cand = []
        for i in range(len(base)):
            for j in range(i + 1, len(base)):
                c = cont(base[i]['bbox'], base[j]['bbox'])
                if c >= CONT_PAIR:
                    cand.append((c, i, j))
        cand.sort(reverse=True)
        used = set()
        for c, i, j in cand:
            if i in used or j in used:
                continue
            used.add(i); used.add(j)
            bi, bj = base[i]['bbox'], base[j]['bbox']
            ub = [min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])]
            uh, uw = ub[3] - ub[1], ub[2] - ub[0]
            # 每人在这张 640 里占的高度（有效像素）
            px640 = max((bi[3] - bi[1]), (bj[3] - bj[1])) / max(1e-6, uh) * 640
            # 现役 256 裁图里每人占的高度
            side_i = max(bi[2] - bi[0], bi[3] - bi[1]) * 1.25
            side_j = max(bj[2] - bj[0], bj[3] - bj[1]) * 1.25
            px256_i = 256 * min(1.0, (bi[3] - bi[1]) / max(1e-6, side_i))
            px256_j = 256 * min(1.0, (bj[3] - bj[1]) / max(1e-6, side_j))
            c2, cx, cy = crop_of(ub, expand=1.06)
            its, _ = pose640.infer(c2)
            got = []
            for z in its:
                nb = [(z[0][0] + cx) / sx, (z[0][1] + cy) / sy,
                      (z[0][2] + cx) / sx, (z[0][3] + cy) / sy]
                kp = [[(q[0] + cx) / VID_W, (q[1] + cy) / VID_H, q[2]] for q in z[2]]
                got.append({'bbox': nb, 'score': z[1], 'kpts': kp})
            # 一对一分配
            pr = []
            for s_i, sb in enumerate((bi, bj)):
                for c_i in range(len(got)):
                    pr.append((iou(sb, got[c_i]['bbox']), s_i, c_i))
            pr.sort(reverse=True)
            pick = {}
            ug = set()
            for v, s_i, c_i in pr:
                if s_i in pick or c_i in ug or v < 0.15:
                    continue
                pick[s_i] = got[c_i]
                ug.add(c_i)
            a1, a2 = one_256(bi), one_256(bj)
            iouA = None
            if a1 and a2:
                iouA = [[round(iou(a1['bbox'], bi), 3), round(iou(a1['bbox'], bj), 3)],
                        [round(iou(a2['bbox'], bi), 3), round(iou(a2['bbox'], bj), 3)]]
            rec = {'t': round(fi / FPS, 2), 'cont': round(c, 3),
                   'ncand': len(got), 'nassigned': len(pick),
                   'px640': round(px640, 1),
                   'px256': round((px256_i + px256_j) / 2, 1),
                   'iou_src': [round(iou(pick[k]['bbox'], (bi, bj)[k]), 3) for k in sorted(pick)],
                   'kpok640': [kp_ok(pick[k]['kpts']) for k in sorted(pick)],
                   'kpok256': [kp_ok(x['kpts']) if x else -1 for x in (a1, a2)],
                   'foot_d': [round(math.hypot(foot(pick[k]['bbox'], pick[k]['kpts'])[0] - foot((bi, bj)[k], None)[0],
                                               foot(pick[k]['bbox'], pick[k]['kpts'])[1] - foot((bi, bj)[k], None)[1]), 1)
                              for k in sorted(pick)],
                   'h640': [round((pick[k]['bbox'][3] - pick[k]['bbox'][1]), 1) for k in sorted(pick)],
                   'h256': [round((x['bbox'][3] - x['bbox'][1]), 1) if x else -1 for x in (a1, a2)],
                   'hsrc': [round((bi, bj)[k][3] - (bi, bj)[k][1], 1) for k in (0, 1)],
                   'iouA': iouA,
                   'bi': [round(v, 1) for v in bi], 'bj': [round(v, 1) for v in bj]}
            pairs.append(rec)
        if fi % 30 == 0:
            print('t=%.2f base=%d 对数=%d' % (fi / FPS, len(base), len(pairs)), flush=True)
cap.release()

with open('P:/tracknet/_tmp_pair640_out.json', 'w', encoding='utf-8') as f:
    json.dump(pairs, f, ensure_ascii=False, indent=1, default=float)

print('\n=== 成对并集 640：共 %d 对 ===' % len(pairs))
if pairs:
    from collections import Counter
    print('每对 640 给出的候选数：', dict(Counter(p['ncand'] for p in pairs)))
    print('一对一配上的个数：', dict(Counter(p['nassigned'] for p in pairs)))
    print('包含度中位 %.2f' % sorted(p['cont'] for p in pairs)[len(pairs) // 2])
    print('每人占输入高度：640 中位 %.0f px  256 中位 %.0f px' % (
        sorted(p['px640'] for p in pairs)[len(pairs) // 2],
        sorted(p['px256'] for p in pairs)[len(pairs) // 2]))
    k6 = [v for p in pairs for v in p['kpok640']]
    k2 = [v for p in pairs for v in p['kpok256'] if v >= 0]
    print('关键点 conf>=0.4 的个数：640 中位 %d（均值 %.2f）  256 中位 %d（均值 %.2f）'
          % (sorted(k6)[len(k6) // 2], sum(k6) / len(k6),
             sorted(k2)[len(k2) // 2], sum(k2) / len(k2)))
    fd = [v for p in pairs for v in p['foot_d']]
    fd.sort()
    print('640 脚点与源框脚点差：中位 %.1f px（同一人应为小数）' % fd[len(fd) // 2])
    # 框高是否更完整：640 与 256 的框高，对着「源框高」看
    h6 = [abs(p['h640'][i] - p['hsrc'][i]) / max(1e-6, p['hsrc'][i]) for p in pairs for i in range(len(p['h640']))]
    h2 = [abs(p['h256'][i] - p['hsrc'][i]) / max(1e-6, p['hsrc'][i]) for p in pairs for i in range(len(p['h256'])) if p['h256'][i] > 0]
    h6.sort(); h2.sort()
    print('框高相对源框的变化：640 中位 %.1f%%  256 中位 %.1f%%' % (100 * h6[len(h6) // 2], 100 * h2[len(h2) // 2]))
    swap = cross = low = 0
    for p in pairs:
        m = p['iouA']
        if not m:
            continue
        if m[0][0] < m[0][1] and m[1][1] < m[1][0]:
            swap += 1
        if m[0][1] > 0.5 and m[1][0] > 0.5:
            cross += 1
        if m[0][0] < 0.3 or m[1][1] < 0.3:
            low += 1
    print('现役 256 在同一对上：两个框交叉（各自更像对方那个人）%d 对，'
          '其中一个抓到对方框>0.5 %d 对，自己那个人 IoU<0.3 %d 对（共 %d 对）'
          % (swap, cross, low, len(pairs)))

    def who_of(box, fi):
        g = gt_of(fi)
        if not g:
            return None
        j = max(range(len(g)), key=lambda k: iou(box, g[k][0]))
        return (names[g[j][1]], iou(box, g[j][0])) if iou(box, g[j][0]) > 0.3 else (None, 0.0)

    cnt = {'same_who': [0, 0], 'diff_who': [0, 0], 'unk': [0, 0]}
    for p in pairs:
        m = p['iouA']
        if not m:
            continue
        fi = int(round(p['t'] * FPS))
        w1, w2 = who_of(p['bi'], fi), who_of(p['bj'], fi)
        if w1[0] is None or w2[0] is None:
            k = 'unk'
        elif w1[0] == w2[0]:
            k = 'same_who'
        else:
            k = 'diff_who'
        cnt[k][0] += 1
        both_same = (m[0][0] > 0.5 and m[1][0] > 0.5) or (m[0][1] > 0.5 and m[1][1] > 0.5)
        cnt[k][1] += both_same
    for k in ('diff_who', 'same_who', 'unk'):
        n, s = cnt[k]
        print('对子类型 %-8s %3d 对，其中「两个人的裁图返回同一个人」%3d 对%s'
              % (k, n, s, ('（%.1f%%）' % (100.0 * s / n) if n else '')))
