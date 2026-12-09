# -*- coding: utf-8 -*-
"""人体解析指纹原料缓存（2026-12-10 02:3x）

用户 12-10 02:2x 三条：
  ① 「只要上衣、和裤子（有人穿长裤有人穿短裤）。其他不要」
  ② 「左臂和右臂衣服不对称，所以他侧身/正面/反面看到的不一样。所以掩膜里面其实可以只留下
     躯干和腿脚，每个分更多段增加解析度」
  ③ 「试试看，只要人体解析，只要白化欧氏，或者两个都要，哪个效果好」

本脚本一次解码，存两套新原料（与 chroma_lab3 同一批帧、同一裁剪、同一批样本顺序）：

  A. 几何细分版（去臂去头，躯干/腿脚各分更多段）
     torso0..7（8 段）、thigh L/R 0..3（8）、shin L/R 0..3（8）、foot L/R 0..1（4）= 28 段 × (L,a,b)

  B. 解析版（SegFormer-B0 18 类，只取 上衣 / 裤裙 两类）
     上衣按「像素高度等分 4 段」= U0..U3，另存整类 Uall
     裤裙同理 = P0..P3，另存 Pall
     全部 pixel 先与「人形掩膜」求交（挡掉地板/球拍误标）

只读 annot.mp4 / pose_tracks / identity_labels / chroma_lab3 的 meta；新增一个缓存。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort

import _t_paths as P

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
CROP_EXPAND = 1.25
MIN_CONF = 0.30
MASK_THR = 0.5
MIN_MASK_AREA = 100
MIN_PX = 8

POSE = ROOT / 'models/pose_estimation_mediapipe_2023mar.onnx'
PARSE = ROOT / 'models/parse/model_fp32.onnx'
CFG = json.load(open(ROOT / 'models/parse/config.json', encoding='utf-8'))
NL = len(CFG['id2label'])
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

UP_CLS = 4                 # Upper-clothes
PANTS_CLS = (5, 6, 7)      # Skirt / Pants / Dress

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

NT = 8          # 躯干分 8 段
NLIMB = 4       # 大腿 / 小腿各分 4 段
NFOOT = 2

GNAMES = ['torso%d' % j for j in range(NT)]
for base in ('thigh', 'shin'):
    for side in ('L', 'R'):
        for j in range(NLIMB):
            GNAMES.append('%s%s%d' % (base, side, j))
for side in ('L', 'R'):
    for j in range(NFOOT):
        GNAMES.append('foot%s%d' % (side, j))
NG = len(GNAMES)

PNAMES = ['U%d' % j for j in range(4)] + ['Uall'] + ['P%d' % j for j in range(4)] + ['Pall']
NP = len(PNAMES)

OUT = ROOT / 'sig' / ('parse_fp_%s.npz' % VAR)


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
    Pt = {}
    for i in range(17):
        if kp[i][2] >= MIN_CONF:
            Pt[i] = (kp[i][0] * VW - x0, kp[i][1] * VH - y0)
    out = {}
    r = max(3, int(round(bw * 0.09)))
    if all(i in Pt for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        for j in range(NT):
            t0, t1 = j / float(NT), (j + 1) / float(NT)
            poly = np.array([lerp(Pt[SHO_L], Pt[HIP_L], t0), lerp(Pt[SHO_R], Pt[HIP_R], t0),
                             lerp(Pt[SHO_R], Pt[HIP_R], t1), lerp(Pt[SHO_L], Pt[HIP_L], t1)], np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 1)
            out['torso%d' % j] = m.astype(bool)
    for base, aL, bL, aR, bR in (('thigh', HIP_L, KNE_L, HIP_R, KNE_R),
                                 ('shin', KNE_L, ANK_L, KNE_R, ANK_R)):
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            if a not in Pt or b not in Pt:
                continue
            for j in range(NLIMB):
                p0 = lerp(Pt[a], Pt[b], j / float(NLIMB))
                p1 = lerp(Pt[a], Pt[b], (j + 1) / float(NLIMB))
                m = np.zeros((h, w), np.uint8)
                cv2.line(m, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))), 1, thickness=2 * r)
                out['%s%s%d' % (base, side, j)] = m.astype(bool)
    rf = max(3, int(round(bw * 0.06)))
    ybot = bb[3] * VH - y0
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        if a not in Pt:
            continue
        ax, ay = Pt[a]
        for j, (ya, yb) in enumerate(((ay - 1.3 * rf, ay), (ay, min(ay + 1.8 * rf, ybot)))):
            xa, xb = int(round(ax - rf)), int(round(ax + rf))
            if xb - xa < 2 or int(yb) - int(ya) < 2:
                continue
            m = np.zeros((h, w), np.uint8)
            m[max(0, int(ya)):max(0, int(yb)), max(0, xa):max(0, xb)] = 1
            out['foot%s%d' % (side, j)] = m.astype(bool)
    return out or None


def band_vals(lab, mask, nb):
    """把 mask 内像素按 y 分位等分成 nb 段，返回 (nb,3) 中位色 + (nb,) 像素数"""
    v = np.zeros((nb, 3), np.float32)
    c = np.zeros(nb, np.int32)
    ys, xs = np.nonzero(mask)
    if len(ys) < MIN_PX * nb:
        return v, c
    o = np.argsort(ys, kind='stable')
    ys = ys[o]; xs = xs[o]
    for j in range(nb):
        a0 = int(len(ys) * j / nb); a1 = int(len(ys) * (j + 1) / nb)
        if a1 - a0 < MIN_PX:
            continue
        px = lab[ys[a0:a1], xs[a0:a1], :].astype(np.float32)
        v[j] = np.median(px, 0)
        c[j] = a1 - a0
    return v, c


def main():
    z0 = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
    M0 = z0['meta']
    print('基准样本 %d（chroma_lab3）' % len(M0))
    frame0 = M0[:, 0].astype(int); tid0 = M0[:, 1].astype(int)
    per_frame = {}
    for k in range(len(frame0)):
        per_frame.setdefault(int(frame0[k]), []).append(k)

    PT = json.load(open(P.pose_json(VAR), encoding='utf-8'))
    ROWS = PT['rows']

    sess_p = ort.InferenceSession(str(POSE), providers=['CPUExecutionProvider'])
    inp_p = sess_p.get_inputs()[0].name
    sess_q = ort.InferenceSession(str(PARSE), providers=['CPUExecutionProvider'])
    inp_q = sess_q.get_inputs()[0].name

    LIM = int(sys.argv[sys.argv.index('--frames') + 1]) if '--frames' in sys.argv else len(ROWS)

    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    G = np.full((len(M0), NG, 3), np.nan, np.float32)
    GN = np.zeros((len(M0), NG), np.int32)
    V = np.full((len(M0), NP, 3), np.nan, np.float32)
    VN = np.zeros((len(M0), NP), np.int32)
    QC = np.zeros((len(M0), 5), np.float32)   # marea, up_frac, pants_frac, ch, cw
    done = np.zeros(len(M0), bool)

    n = 0
    while n < min(len(ROWS), LIM):
        ok, fr = cap.read()
        if not ok:
            break
        ks = per_frame.get(n)
        if ks:
            lab_full = None
            for k in ks:
                e = None
                t = int(tid0[k])
                for x in ROWS[n]['dets']:
                    if x['id'] == t:
                        e = x; break
                if e is None:
                    continue
                bb = e.get('bbox')
                if not bb or len(bb) < 4:
                    continue
                bw = (bb[2] - bb[0]) * VW; bh = (bb[3] - bb[1]) * VH
                if bw < 8 or bh < 20:
                    continue
                cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
                side = max(bw, bh) * CROP_EXPAND
                x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
                x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                crop = fr[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                if lab_full is None:
                    lab_full = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
                lab = lab_full[y0:y1, x0:x1]

                # --- 姿态 → 人形掩膜 ---
                inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
                raw = np.asarray(sess_p.run(None, {inp_p: inp[None, ...]})[2]).reshape(256, 256)
                raw = raw.astype(np.float32)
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

                # --- 解析 ---
                s = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_LINEAR)
                rgb = cv2.cvtColor(s, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                xq = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None, ...].astype(np.float32)
                lg = sess_q.run(None, {inp_q: xq})[0]
                if lg.ndim == 4 and lg.shape[1] != NL:
                    lg = lg.transpose(0, 3, 1, 2)
                pl = lg[0].argmax(0).astype(np.uint8)
                pl = cv2.resize(pl, (cw, ch), interpolation=cv2.INTER_NEAREST)

                # --- A. 几何细分 ---
                mf = seg_masks(e, x0, y0, cw, ch)
                if mf:
                    for j, nm in enumerate(GNAMES):
                        m = mf.get(nm)
                        if m is None:
                            continue
                        c_all = int(m.sum())
                        if c_all < MIN_PX:
                            continue
                        px = lab[m][:, :3].astype(np.float32) - np.array([0.0, 128.0, 128.0], np.float32)
                        G[k, j] = px.mean(0)
                        GN[k, j] = c_all

                # --- B. 解析（上衣 / 裤裙，交人形掩膜）---
                up_m = (pl == UP_CLS) & mk
                pa_m = np.isin(pl, PANTS_CLS) & mk
                marea = int(mk.sum())
                ua = int(up_m.sum()); pb = int(pa_m.sum())
                uv, uc = band_vals(lab, up_m, 4)
                pv, pc = band_vals(lab, pa_m, 4)
                V[k, 0:4] = uv; VN[k, 0:4] = uc
                V[k, 4:8] = pv; VN[k, 4:8] = pc
                if ua >= MIN_PX:
                    V[k, 8] = np.median(lab[up_m][:, :3].astype(np.float32) - np.array([0.0, 128.0, 128.0], np.float32), 0)
                    VN[k, 8] = ua
                if pb >= MIN_PX:
                    V[k, 9] = np.median(lab[pa_m][:, :3].astype(np.float32) - np.array([0.0, 128.0, 128.0], np.float32), 0)
                    VN[k, 9] = pb
                QC[k] = [marea, ua / max(1, marea), pb / max(1, marea), ch, cw]
                done[k] = True
        n += 1
        if n % 500 == 0:
            print('  帧 %d / %d，已完成样本 %d' % (n, len(ROWS), int(done.sum())), flush=True)
    cap.release()

    np.savez_compressed(OUT, g=G, gn=GN, v=V, vn=VN, qc=QC, done=done,
                        meta=M0, gnames=np.array(GNAMES), pnames=np.array(PNAMES),
                        var=VAR, up_cls=UP_CLS, pants_cls=np.array(PANTS_CLS))
    print('已写', OUT.name, '样本 %d / 应做 %d' % (int(done.sum()), len(M0)))
    q = QC[done]
    print('人形面积 中位 %d；上衣占人形 %.1f%%；裤占人形 %.1f%%'
          % (np.median(q[:, 0]), 100 * np.median(q[:, 1]), 100 * np.median(q[:, 2])))
    print('上衣有数据 %d / %d 样本；裤有数据 %d / %d'
          % (int((VN[done, 8] > 0).sum()), int(done.sum()), int((VN[done, 9] > 0).sum()), int(done.sum())))


if __name__ == '__main__':
    main()
