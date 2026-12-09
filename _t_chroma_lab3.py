# -*- coding: utf-8 -*-
"""34 段掩膜 · 带亮度 L 的原料缓存（2026-12-09 23:2x）

起因（用户 12-09 23:0x 第 2 条）：
  「骨架颜色相比原图差别很大。例如张华，短裤是黑色的，膝盖附近是白色的护膝，鞋子是白色的，
    然而骨架中从髋到脚几乎全是灰色的。」

诊断（`_t_seg_lab_diag.py`，张华 8 帧抽样）：
  thighL0   L 31.5  a -4.0  b +0.0     ← 黑短裤
  shinR0    L 176.5 a -5.0  b +3.0     ← 白护膝 / 白袜
  footL0    L 181.0 a -3.5  b +7.0     ← 白鞋
  L 跨度 150，而 a、b 三层几乎重合 ⇒ 在只画 (a,b) 的骨架图上必然全变成中性灰。
**不是采样错了，是亮度从头到尾没进过指纹（68 维 = 34 段 × 只有 a,b）。**

本脚本一次解码，同时存 M0（段内全部像素）与 M1（人形内像素）两套 **L,a,b 三分量**均值，
外加段内像素数与关键点置信度。口径与 `_t_chroma_humanseg.py` 完全一致（同一次遍历、同一裁剪），
只是把原来的 (a,b) 扩成 (L,a,b)，供 `_t_chroma_lab3_eval.py` 做 A/B。

只读：annot.mp4 / pose_tracks / identity_labels。新增一个缓存。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
CROP_EXPAND = 1.25
MIN_CONF = 0.30
MASK_THR = 0.5
MIN_IN_PX = 15
MIN_MASK_AREA = 100
OUT = ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR)
MODEL = ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx'

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]
FOOT = [('foot', ANK_L, ANK_R, 2)]

NAMES = ['torso%d' % j for j in range(4)]
for base, _, _, _, _, n in LIMB:
    for side in ('L', 'R'):
        for j in range(n):
            NAMES.append('%s%s%d' % (base, side, j))
for base, _, _, n in FOOT:
    for side in ('L', 'R'):
        for j in range(n):
            NAMES.append('%s%s%d' % (base, side, j))
NAMES += ['head0', 'head1']
NS = len(NAMES)
SEG_KP = {}
for j in range(4):
    SEG_KP['torso%d' % j] = (SHO_L, SHO_R, HIP_L, HIP_R)
for base, aL, bL, aR, bR, n in LIMB:
    for side, a, b in (('L', aL, bL), ('R', aR, bR)):
        for j in range(n):
            SEG_KP['%s%s%d' % (base, side, j)] = (a, b)
for side, a in (('L', ANK_L), ('R', ANK_R)):
    for j in range(2):
        SEG_KP['foot%s%d' % (side, j)] = (a,)
for j in range(2):
    SEG_KP['head%d' % j] = (NOSE, EYE_L, EYE_R, EAR_L, EAR_R)


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def seg_masks(e, x0, y0, w, h):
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
            if xb - xa < 2 or int(yb) - int(ya) < 2:
                continue
            m = np.zeros((h, w), np.uint8)
            m[max(0, int(ya)):max(0, int(yb)), max(0, xa):max(0, xb)] = 1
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
    LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))
    ASSIGN = {int(k): v for k, v in LB['data']['assign'].items()}
    SEG_OF_FRAME = {t: [(s['f0'], s['f1'], i, s['who']) for i, s in enumerate(v)] for t, v in ASSIGN.items()}

    def who_of(tid, f):
        for (f0, f1, i, w) in SEG_OF_FRAME.get(tid, []):
            if f0 <= f <= f1:
                return i, w, f0, f1
        return None

    PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
    ROWS = PT['rows']
    print('追踪 %d 帧 / %d 检测；人标 %d 号' % (len(ROWS), PT['n_det'], len(ASSIGN)))

    per_frame = []
    for n, r in enumerate(ROWS):
        lst = []
        for e in r['dets']:
            w = who_of(e['id'], n)
            if w is None or w[1] < 0:
                continue
            lst.append((e, w[0], w[1], w[2], w[3]))
        per_frame.append(lst)
    print('进真值集的检测 %d' % sum(len(x) for x in per_frame))

    if OUT.exists() and '--force' not in sys.argv:
        print('缓存已存在：', OUT.name, '（--force 重算）')
        return

    sess = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name

    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    META = []
    NA = []; NI = []
    MA3 = []; MI3 = []
    CN = []
    LIM = int(sys.argv[sys.argv.index('--frames') + 1]) if '--frames' in sys.argv else len(ROWS)
    n = 0
    nfail = 0
    while n < min(len(ROWS), LIM):
        ok, fr = cap.read()
        if not ok:
            break
        lst = per_frame[n]
        if lst:
            lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
            H, W = lab.shape[:2]
            for (e, segi, w_, f0, f1) in lst:
                bb = e.get('bbox')
                if not bb or len(bb) < 4:
                    continue
                bw = (bb[2] - bb[0]) * VW
                bh = (bb[3] - bb[1]) * VH
                if bw < 8 or bh < 20:
                    continue
                cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
                side = max(bw, bh) * CROP_EXPAND
                x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
                x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                crop = fr[y0:y1, x0:x1]
                clab = lab[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]

                inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
                outs = sess.run(None, {iname: inp[None, ...]})
                raw = np.asarray(outs[2]).reshape(256, 256).astype(np.float32)
                if raw.min() < -0.5 or raw.max() > 1.5:
                    raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60)))
                mk = cv2.resize(raw, (cw, ch), interpolation=cv2.INTER_LINEAR) > MASK_THR

                kp = e.get('kpts') or []
                pts = [(kp[i][0] * VW - x0, kp[i][1] * VH - y0) for i in range(17)
                       if i < len(kp) and kp[i][2] >= MIN_CONF]
                ncomp, cc = cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)
                keep = np.zeros_like(mk)
                for c in range(1, ncomp):
                    dm = cc == c
                    area = int(dm.sum())
                    if area < MIN_MASK_AREA:
                        continue
                    hit = sum(1 for (px_, py_) in pts
                              if 0 <= int(py_) < ch and 0 <= int(px_) < cw and dm[int(py_), int(px_)])
                    if hit >= 2 or (hit >= 1 and area > 0.05 * ch * cw):
                        keep |= dm
                mk = keep
                marea = int(mk.sum())

                mf = seg_masks(e, x0, y0, cw, ch)
                if not mf:
                    continue
                conf = [float(kp[i][2]) for i in range(17)] if len(kp) >= 17 else []
                if len(conf) < 17:
                    conf = conf + [0.0] * (17 - len(conf))

                na = np.zeros(NS, np.int32); ni = np.zeros(NS, np.int32)
                ma = np.zeros((NS, 3), np.float32); mi = np.zeros((NS, 3), np.float32)
                cn = np.zeros(NS, np.float32)
                for j, nm in enumerate(NAMES):
                    m = mf.get(nm)
                    if m is None:
                        continue
                    c_all = int(m.sum())
                    if c_all < 8:
                        continue
                    px = clab[m][:, 0:3].astype(np.float32) - np.array([0.0, 128.0, 128.0], np.float32)
                    ma[j] = px.mean(0)
                    na[j] = c_all
                    sel = m & mk if marea >= MIN_MASK_AREA else np.zeros((ch, cw), bool)
                    if int(sel.sum()) >= MIN_IN_PX:
                        q = clab[sel][:, 0:3].astype(np.float32) - np.array([0.0, 128.0, 128.0], np.float32)
                        mi[j] = q.mean(0)
                        ni[j] = int(sel.sum())
                    need = SEG_KP[nm]
                    c = min(conf[i] for i in need)
                    cn[j] = c if c >= MIN_CONF else 0.0
                if na.sum() <= 0:
                    continue
                META.append([n, int(e['id']), segi, w_, f0, f1, round(bw, 1), round(bh, 1)])
                NA.append(na); NI.append(ni); MA3.append(ma); MI3.append(mi); CN.append(cn)
                if marea < MIN_MASK_AREA:
                    nfail += 1
        n += 1
        if n % 500 == 0:
            print('  帧 %d / %d' % (n, len(ROWS)), flush=True)
    cap.release()

    np.savez_compressed(OUT, meta=np.array(META, np.int32), na=np.stack(NA), ni=np.stack(NI),
                        ma3=np.stack(MA3), mi3=np.stack(MI3), cn=np.stack(CN),
                        names=np.array(NAMES), var=VAR, thr=MASK_THR,
                        crop_expand=CROP_EXPAND, min_conf=MIN_CONF)
    print('已写', OUT.name, '样本 %d  mask 失败 %d (%.1f%%)'
          % (len(META), nfail, 100.0 * nfail / max(1, len(META))))


if __name__ == '__main__':
    main()
