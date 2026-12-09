# -*- coding: utf-8 -*-
"""掩膜形状对比图：骨架圆盘 vs 人形分割边界（2026-12-09，只读）

每行 3 格：
  ① 裁图原图
  ② 现行 34 段掩膜的**形状**（细轮廓 + 半透明填充）—— 看「一串圆盘」怎么溢出
  ③ 人形分割掩膜边界（绿） + 骨架线（白）—— 模型给的人形边界
输出 sig/seg_shape.png
"""
import json
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
CROP_EXPAND = 1.25
MIN_CONF = 0.30
MODEL = ROOT / 'models' / 'pose_estimation_mediapipe_2023mar.onnx'

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]
BONES = [(SHO_L, ELB_L), (ELB_L, WRI_L), (SHO_R, ELB_R), (ELB_R, WRI_R),
         (SHO_L, HIP_L), (SHO_R, HIP_R), (HIP_L, HIP_R),
         (HIP_L, KNE_L), (KNE_L, ANK_L), (HIP_R, KNE_R), (KNE_R, ANK_R),
         (SHO_L, SHO_R)]


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def seg_masks(e, x0, y0, w, h):
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) < 17 or not bb:
        return None
    bw = (bb[2] - bb[0]) * VW
    bh = (bb[3] - bb[1]) * VH
    if bw < 8 or bh < 20:
        return None
    P = {i: (kp[i][0] * VW - x0, kp[i][1] * VH - y0) for i in range(17) if kp[i][2] >= MIN_CONF}
    out = {}
    r = max(3, int(round(bw * 0.09)))
    if all(i in P for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            poly = np.array([lerp(P[SHO_L], P[HIP_L], t0), lerp(P[SHO_R], P[HIP_R], t0),
                             lerp(P[SHO_R], P[HIP_R], t1), lerp(P[SHO_L], P[HIP_L], t1)], np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 1)
            out['torso%d' % j] = m.astype(bool)
    for base, aL, bL, aR, bR, n in LIMB:
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            if a not in P or b not in P:
                continue
            for j in range(n):
                p0 = lerp(P[a], P[b], j / float(n))
                p1 = lerp(P[a], P[b], (j + 1) / float(n))
                m = np.zeros((h, w), np.uint8)
                cv2.line(m, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))), 1, thickness=2 * r)
                out['%s%s%d' % (base, side, j)] = m.astype(bool)
    rf = max(3, int(round(bw * 0.06)))
    ybot = bb[3] * VH - y0
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        if a not in P:
            continue
        ax, ay = P[a]
        for j, (ya, yb) in enumerate(((ay - 1.3 * rf, ay), (ay, min(ay + 1.8 * rf, ybot)))):
            xa, xb = int(round(ax - rf)), int(round(ax + rf))
            ya2, yb2 = int(round(ya)), int(round(yb))
            if xb - xa < 2 or yb2 - ya2 < 2:
                continue
            m = np.zeros((h, w), np.uint8)
            m[max(0, ya2):max(0, yb2), max(0, xa):max(0, xb)] = 1
            out['foot%s%d' % (side, j)] = m.astype(bool)
    hp = [P[i] for i in (NOSE, EYE_L, EYE_R, EAR_L, EAR_R) if i in P]
    if hp:
        cx = int(np.mean([p[0] for p in hp])); cy = int(np.mean([p[1] for p in hp]))
        rr = max(4, int(round(bh * 0.06)))
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (cx, cy), rr, 1, -1)
        mb = m.astype(bool)
        yy = np.arange(h)[:, None]
        out['head0'] = mb & (yy < cy)
        out['head1'] = mb & (yy >= cy)
    return out or None


def main():
    sess = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name
    d = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
    rows = d['rows']
    samples = [(250, 2, '#2 ZH 8.3s  near'),
               (3010, 28, '#28 cici 100.3s  far'),
               (3400, 31, '#31 ZH 113.3s  bent')]
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    S = 420
    tiles = []
    for fi, tid, tag in samples:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        e = next((z for z in rows[fi]['dets'] if z['id'] == tid), None)
        if e is None:
            continue
        bb = e['bbox']
        cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
        side = max((bb[2] - bb[0]) * VW, (bb[3] - bb[1]) * VH) * CROP_EXPAND
        x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
        x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
        crop = fr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        sc = S / max(cw, ch)

        inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
        outs = sess.run(None, {iname: inp[None, ...]})
        raw = np.asarray(outs[2]).reshape(256, 256).astype(np.float32)
        if raw.min() < -0.5 or raw.max() > 1.5:
            raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60)))
        mk = cv2.resize(raw, (cw, ch), interpolation=cv2.INTER_LINEAR) > 0.5
        kp = e['kpts']
        pts = [(kp[i][0] * VW - x0, kp[i][1] * VH - y0) for i in range(17) if kp[i][2] >= MIN_CONF]
        ncomp, cc = cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)
        keep = np.zeros_like(mk)
        for c in range(1, ncomp):
            dm = cc == c
            area = int(dm.sum())
            if area < 100:
                continue
            hit = sum(1 for (px, py) in pts
                      if 0 <= int(py) < ch and 0 <= int(px) < cw and dm[int(py), int(px)])
            if hit >= 2 or (hit >= 1 and area > 0.05 * ch * cw):
                keep |= dm
        mk = keep

        mf = seg_masks(e, x0, y0, cw, ch)
        union = np.zeros((ch, cw), bool)
        for m in (mf or {}).values():
            union |= m
        ov = 1 - (union & mk).sum() / max(1, union.sum())

        # ① 原图
        a = cv2.resize(crop, (int(cw * sc), int(ch * sc)), interpolation=cv2.INTER_AREA)
        # ② 34 段掩膜形状：逐段细轮廓（不同颜色）+ 半透明填充
        b = a.copy()
        bb2 = cv2.resize(np.zeros((ch, cw, 3), np.uint8), (a.shape[1], a.shape[0]))
        cols = [(60, 60, 255), (60, 200, 255), (255, 160, 60), (255, 80, 200),
                (120, 255, 120), (200, 200, 80)]
        for i, (nm, m) in enumerate((mf or {}).items()):
            mm = cv2.resize(m.astype(np.uint8), (a.shape[1], a.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(mm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(b, cnts, -1, cols[i % len(cols)], 1, cv2.LINE_AA)
        b = cv2.addWeighted(b, 0.55, a, 0.45, 0)
        # ③ 人形边界 + 骨架
        c = a.copy()
        mm = cv2.resize(mk.astype(np.uint8), (a.shape[1], a.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(c, cnts, -1, (0, 235, 0), 2, cv2.LINE_AA)
        for (i, j) in BONES:
            if kp[i][2] >= MIN_CONF and kp[j][2] >= MIN_CONF:
                p1 = (int((kp[i][0] * VW - x0) * sc), int((kp[i][1] * VH - y0) * sc))
                p2 = (int((kp[j][0] * VW - x0) * sc), int((kp[j][1] * VH - y0) * sc))
                cv2.line(c, p1, p2, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append((tag, a, b, c, ov))

    H = 30
    W = max(t[1].shape[1] for t in tiles)
    canvas = np.full((H + len(tiles) * (max(t[1].shape[0] for t in tiles) + H), W * 3, 3), 22, np.uint8)
    for i, (tag, a, b, c, ov) in enumerate(tiles):
        y = H + i * (a.shape[0] + H)
        for j, img in enumerate((a, b, c)):
            canvas[y:y + img.shape[0], j * W:j * W + img.shape[1]] = img
        cv2.putText(canvas, '%s   skeleton-mask overflow %.1f%%' % (tag, 100 * ov),
                    (8, y - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
    out = ROOT / 'sig' / 'seg_shape.png'
    cv2.imwrite(str(out), canvas)
    print('已写', out, canvas.shape)


if __name__ == '__main__':
    main()
