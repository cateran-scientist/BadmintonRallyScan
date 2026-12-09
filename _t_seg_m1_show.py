# -*- coding: utf-8 -*-
"""M1 到底切掉了什么：逐像素图 + 前臂放大

每行一个样本，5 格：
  ① 原图（裁图口径 1.25×，与生产/缓存一致）
  ② M0 采样范围 = 34 段骨架掩膜的全部像素（黄）
  ③ M1 保留 = 段像素 ∩ 人形 mask（绿）
  ④ M1 切掉 = 段像素 − 人形 mask（红）
  ⑤ 前臂放大：同一块区域的 ③+④ 放大（看清切的是不是袖口）

只读：annot.mp4 / pose_tracks / models。输出 sig/m1_mask.png
"""
import json
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
CROP_EXPAND = 1.25
MIN_CONF = 0.30
MASK_THR = 0.5
MODEL = ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx'

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]

SAMPLES = [(200, 1, '#1 郭 3.3s'), (200, 3, '#3 梁 3.3s'),
           (250, 2, '#2 张华 8.3s'), (3005, 20, '#20 cici 100.1s')]


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def seg_masks(e, x0, y0, w, h):
    """照抄生产/缓存口径的 34 段掩膜。"""
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) < 17 or not bb or len(bb) < 4:
        return None
    bw = (bb[2] - bb[0]) * VW
    bh = (bb[3] - bb[1]) * VH
    if bw < 8 or bh < 20:
        return None
    P = {}
    for i in range(17):
        if kp[i][2] >= MIN_CONF:
            P[i] = (kp[i][0] * VW - x0, kp[i][1] * VH - y0)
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


def keep_largest_comp(mb, anchor):
    """只保留含本人骨架点的连通域（防止 mask 点亮旁人）。"""
    n, lab = cv2.connectedComponents(mb.astype(np.uint8))
    if n <= 1:
        return mb
    pts = np.argwhere(anchor)
    if len(pts) == 0:
        return mb
    ids, cnt = np.unique(lab[mb], return_counts=True)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return mb
    hit = set()
    for y, x in pts[::max(1, len(pts) // 200)]:
        hit.add(int(lab[y, x]))
    hit.discard(0)
    if not hit:
        return mb
    return np.isin(lab, list(hit))


FONT = '/c/Windows/Fonts/msyh.ttc'
f_t = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 19)
f_s = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 16)


def main():
    sess = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name
    PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
    rows = PT['rows']
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    S = 340
    GAP = 6
    TITLE = 30          # 每行上方留给标题的黑带
    HEAD = 34
    PITCH = S + GAP + TITLE
    canvas = np.full((HEAD + len(SAMPLES) * PITCH, 5 * (S + GAP) + GAP, 3), 26, np.uint8)
    texts = []
    for ri, (fi, tid, tag) in enumerate(SAMPLES):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            print('读帧失败', fi); continue
        e = next((z for z in rows[fi]['dets'] if z['id'] == tid), None)
        if e is None:
            print('无检测', fi, tid); continue
        bb = e['bbox']
        cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
        side = max((bb[2] - bb[0]) * VW, (bb[3] - bb[1]) * VH) * CROP_EXPAND
        x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
        x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
        crop = fr[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        if crop.size == 0:
            continue
        inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
        outs = sess.run(None, {iname: inp[None, ...]})
        raw = np.asarray(outs[2]).reshape(256, 256).astype(np.float32)
        if raw.max() > 1.5 or raw.min() < -0.5:
            raw = 1.0 / (1.0 + np.exp(-raw))
        mb = cv2.resize(raw, (cw, ch), interpolation=cv2.INTER_LINEAR) > MASK_THR

        segs = seg_masks(e, x0, y0, cw, ch) or {}
        union = np.zeros((ch, cw), bool)
        for m in segs.values():
            union |= m
        anchor = union & mb
        mb = keep_largest_comp(mb, anchor) if anchor.any() else mb
        keep = union & mb
        drop = union & ~mb

        a = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
        def paint(mask, col):
            out = a.copy()
            mm = cv2.resize(mask.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
            out[mm] = (0.35 * out[mm] + 0.65 * np.array(col, np.float32)).astype(np.uint8)
            return out
        b = paint(union, (60, 235, 245))     # 黄 = M0 全部段像素
        c = paint(keep, (70, 210, 70))       # 绿 = M1 保留
        d = paint(drop, (40, 40, 245))       # 红 = M1 切掉

        # 前臂放大：挑像素最多的 farm 段
        farms = [(k, v) for k, v in segs.items() if k.startswith('farm')]
        farms.sort(key=lambda kv: -kv[1].sum())
        if farms:
            mk = farms[0][1]
            ys, xs = np.where(mk)
            by0, by1 = ys.min(), ys.max(); bx0, bx1 = xs.min(), xs.max()
            padx = int(0.5 * (bx1 - bx0)) + 6; pady = int(0.5 * (by1 - by0)) + 6
            cx0 = max(0, bx0 - padx); cx1 = min(cw, bx1 + padx)
            cy0 = max(0, by0 - pady); cy1 = min(ch, by1 + pady)
            # 放大图：原图 + 保留绿 + 切掉红 + 段边界蓝
            zc = crop[cy0:cy1, cx0:cx1].copy()
            kk = keep[cy0:cy1, cx0:cx1]; dd = drop[cy0:cy1, cx0:cx1]
            zc[kk] = (0.30 * zc[kk] + 0.70 * np.array([70, 210, 70], np.float32)).astype(np.uint8)
            zc[dd] = (0.30 * zc[dd] + 0.70 * np.array([40, 40, 245], np.float32)).astype(np.uint8)
            zc = cv2.resize(zc, (S, S), interpolation=cv2.INTER_NEAREST)
            names = farms[0][0]
        else:
            zc = a.copy(); names = '-'

        panels = [a, b, c, d, zc]
        y = HEAD + ri * PITCH + TITLE
        for j, img in enumerate(panels):
            xx = GAP + j * (S + GAP)
            canvas[y:y + S, xx:xx + S] = img
            cv2.rectangle(canvas, (xx, y), (xx + S - 1, y + S - 1), (60, 60, 60), 1)
        ov = union.sum(); kv_ = keep.sum(); dv = drop.sum()
        print('%-14s 段像素 %6d  保留 %6d (%4.1f%%)  切掉 %6d  放大段 %s'
              % (tag, ov, kv_, 100 * kv_ / max(1, ov), dv, names))
        texts.append('%s    段像素 %d → 人形内 %d（保留 %.1f%%）    前臂放大：%s' %
                     (tag, ov, kv_, 100 * kv_ / max(1, ov), names))

    im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    heads = ['① 原图（裁图）', '② M0 采样范围（34 段全部像素）', '③ M1 保留（人形内）',
             '④ M1 切掉（人形外）', '⑤ 同一块放大（绿留 / 红切）']
    for j, hd in enumerate(heads):
        dr.text((GAP + j * (S + GAP) + 4, 6), hd, font=f_s, fill=(205, 205, 205))
    for ri, tx in enumerate(texts):
        y = HEAD + ri * PITCH
        dr.rectangle([0, y, 5 * (S + GAP) + GAP, y + TITLE - 4], fill=(26, 26, 26))
        dr.text((GAP + 2, y + 4), tx, font=f_t, fill=(200, 200, 200))
    im.save(str(ROOT / 'sig' / 'm1_mask.png'))
    print('已写 sig/m1_mask.png')


if __name__ == '__main__':
    main()
