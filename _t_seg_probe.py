# -*- coding: utf-8 -*-
"""探针：现役 MediaPipe 姿态模型的分割头能不能给「人形边界」（2026-12-09）

背景：色度指纹的掩膜是「骨架点 + 固定线宽」画出来的，等于一串圆盘，必然溢出到背景。
§28 已证明收窄线宽治不了（「整段落在背景上」占 45.9%）。

发现：`models/pose_estimation_mediapipe_2023mar.onnx` 的第 3 个输出
`Identity_2 = [1,256,256,1]` 就是 MediaPipe Pose 自带的**人体分割掩膜**，生产代码
`pose_exp.MediaPipePose.infer` 只取了 out[0]（landmarks），把它丢掉了。

本脚本只读：对几个有代表性的检测，跑一次裁图 → 拿 mask → 和 34 段骨架掩膜比，
量「骨架掩膜有多少像素落在人形之外」，并出图肉眼核对。

输出：sig/seg_probe.png（N 行 4 格）
  ① 裁图原图   ② mask 热图   ③ mask>0.5 半透明叠加
  ④ 34 段骨架掩膜按「在 mask 内/外」着色（绿=人形内，红=溢出到背景）
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VIDEO = ROOT / 'annot.mp4'
MODEL = ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx'
VW, VH = 1920.0, 1080.0
CROP_EXPAND = 1.25
MIN_CONF = 0.30
THR = 0.5                    # mask 二值化阈值

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def seg_masks(e, x0, y0):
    """生产口径的 34 段掩膜（照抄 `_t_chroma_idlab_stats.py`，坐标 = 裁图像素）。"""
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
    h = w = 0
    # 尺寸从 P 的极值反推不出来，由调用方传；这里用 bbox 推
    w = int(round((bb[2] - bb[0]) * VW * (1 + 2 * 0.0)))
    return None


def seg_masks2(e, x0, y0, w, h):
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
                             lerp(P[SHO_R], P[HIP_R], t1), lerp(P[SHO_L], P[HIP_L], t1)],
                            np.int32)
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

    samples = [(250, 2, '#2 ZH 近 8.3s'), (3010, 28, '#28 cici 中 100.3s'),
               (3400, 31, '#31 ZH 弯腰 113.3s'), (5090, 43, '#43 cici 立柱 169.7s'),
               (4700, 34, '#34 cici 156.7s'), (710, 11, '#11 zpy 23.7s')]

    cap = cv2.VideoCapture(str(VIDEO))
    tiles = []
    for fi, tid, tag in samples:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            print('读帧失败', fi); continue
        row = rows[fi] if fi < len(rows) else None
        if row is None:
            print('无行', fi); continue
        e = next((z for z in row['dets'] if z['id'] == tid), None)
        if e is None:
            print('无检测', fi, tid, [z['id'] for z in row['dets']]); continue
        bb = e['bbox']
        cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
        side = max((bb[2] - bb[0]) * VW, (bb[3] - bb[1]) * VH) * CROP_EXPAND
        x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
        x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
        crop = fr[y0:y1, x0:x1]
        if crop.size == 0:
            print('空裁图', fi); continue
        ch, cw = crop.shape[:2]

        inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
        outs = sess.run(None, {iname: inp[None, ...]})
        raw = np.asarray(outs[2]).reshape(256, 256)
        rng = (float(raw.min()), float(raw.max()), float(raw.mean()))

        m256 = raw.astype(np.float32)
        if m256.max() > 1.5 or m256.min() < -0.5:      # 若是 logits 就 sigmoid
            m256 = 1.0 / (1.0 + np.exp(-m256))
        mk = cv2.resize(m256, (cw, ch), interpolation=cv2.INTER_LINEAR)
        mb = mk > THR

        segs = seg_masks2(e, x0, y0, cw, ch)
        union = np.zeros((ch, cw), bool)
        nseg = 0
        if segs:
            for k, m in segs.items():
                union |= m
                nseg += 1
        inter = union & mb
        ov = union.sum()
        bg_ratio = 1.0 - inter.sum() / max(1, ov)

        # 每段背景占比（整段落在背景上的有几段）
        dead = 0
        per = []
        if segs:
            for k, m in segs.items():
                s = m.sum()
                if s < 8:
                    per.append((k, None, int(s))); continue
                q = float((m & ~mb).sum()) / s
                per.append((k, q, int(s)))
                if q > 0.8:
                    dead += 1

        print('%-22s id%-3d 帧%4d 裁图 %dx%d  mask[min %.3f max %.3f mean %.3f] '
              '骨架掩膜 %d 段 %d px 溢出 %.1f%% 整段在背景 %d 段'
              % (tag, tid, fi, cw, ch, rng[0], rng[1], rng[2], nseg, ov, 100 * bg_ratio, dead))
        if per:
            worst = sorted([x for x in per if x[1] is not None], key=lambda z: -z[1])[:5]
            print('      最溢出的 5 段：' + '  '.join('%s %.0f%%(%dpx)' % (k, 100 * q, s)
                                                for k, q, s in worst))

        # ---- 出图 ----
        S = 320
        a = cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)
        heat = cv2.applyColorMap((np.clip(mk, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.resize(heat, (S, S), interpolation=cv2.INTER_NEAREST)
        b = heat
        c = a.copy()
        red = np.zeros_like(a); red[..., 2] = 255
        al = cv2.resize(mb.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
        c = np.where(al[..., None] > 0, (0.55 * c + 0.45 * red).astype(np.uint8), c)
        dd = a.copy()
        ua = cv2.resize(union.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
        ia = cv2.resize(inter.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
        dd[ua & ~ia] = (0.25 * dd[ua & ~ia] + 0.75 * np.array([0, 0, 255])).astype(np.uint8)   # 红=溢出
        dd[ua & ia] = (0.45 * dd[ua & ia] + 0.55 * np.array([0, 220, 0])).astype(np.uint8)     # 绿=人形内
        tiles.append((tag, a, b, c, dd, bg_ratio, dead, nseg))

    if not tiles:
        print('无样本'); return
    HEAD = 34
    TW = 320
    canvas = np.full((HEAD + len(tiles) * TW, TW * 4, 3), 24, np.uint8)
    f = cv2.FONT_HERSHEY_SIMPLEX
    for i, (tag, a, b, c, dd, bg, dead, nseg) in enumerate(tiles):
        y = HEAD + i * TW
        for j, img in enumerate((a, b, c, dd)):
            canvas[y:y + TW, j * TW:(j + 1) * TW] = img
        txt = '%s   骨架掩膜溢出 %.1f%%   整段在背景 %d/%d 段' % (tag, 100 * bg, dead, nseg)
        cv2.putText(canvas, txt.encode('gbk', 'replace').decode('gbk') if False else
                    '%s  overflow %.1f%%  dead-seg %d/%d' % (tag, 100 * bg, dead, nseg),
                    (8, y - 10), f, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
    out = ROOT / 'sig' / 'seg_probe.png'
    cv2.imwrite(str(out), canvas)
    print('已写', out)


if __name__ == '__main__':
    main()
