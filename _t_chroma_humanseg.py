# -*- coding: utf-8 -*-
"""色度指纹 · 人形分割掩膜版（M0/M1/M2，2026-12-09）

背景：现行掩膜 = 骨架点 + 固定线宽 = 一串圆盘，溢出到背景（§27/§28）。
§28 已证明收窄线宽治不了「整段落在背景上」（45.9%）。

本脚本：在**同一次视频解码**里，对每个检测同时算三套原料：
  M0  现行：34 段掩膜的像素算术均值（= `_t_chroma_idlab_stats.py` 的 mean，用于对齐校验）
  M1  硬交集：34 段掩膜 ∩ 人形 mask（只保留含本人骨架点的连通域）
  M2  软权重：由 n_in/n_out + mean_in/mean_out 在离线阶段合成（本脚本只存原料）

人形 mask 来源：`models/pose_estimation_mediapipe_2023mar.onnx` 的第 3 个输出
`Identity_2 = [1,256,256,1]`（logits，需 sigmoid）。生产代码 `pose_exp.MediaPipePose.infer`
只取了 out[0]，把 mask 丢掉了；这里单独跑一次裁图推理取 mask，**不影响关键点口径**。

★ 裁图口径：1.25× 正方形（与 `pose_exp.crop_of` 一致），34 段掩膜在此坐标系内计算。
  不用 stats 脚本的 PAD 窗口，以免 mask 需要覆盖到窗口之外。

只读输入：annot.mp4 / pose_tracks / identity_labels。只新增一个缓存。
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
MIN_IN_PX = 15          # M1 判该段有数据的最小像素
MIN_MASK_AREA = 100
OUT = ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR)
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
    """生产口径的 34 段掩膜（照抄 `_t_chroma_idlab_stats.py`）。"""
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
    LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))
    ASSIGN = {int(k): v for k, v in LB['data']['assign'].items()}
    SEG_OF_FRAME = {}
    for tid, segs in ASSIGN.items():
        SEG_OF_FRAME[tid] = [(s['f0'], s['f1'], i, s['who']) for i, s in enumerate(segs)]

    def who_of(tid, f):
        for (f0, f1, i, who) in SEG_OF_FRAME.get(tid, []):
            if f0 <= f <= f1:
                return i, who, f0, f1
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
    NA = []      # 段内全部像素
    NI = []      # 段内人形像素
    MA = []      # 段内全部均值 (a,b)
    MI = []      # 段内人形内均值 (a,b)
    CN = []      # 关键点最低置信度
    DET = []     # mask_area, union_area, inter_area, crop_w, crop_h, n_comp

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
            for (e, segi, who, f0, f1) in lst:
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

                # ---- mediapipe 取 mask ----
                inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
                outs = sess.run(None, {iname: inp[None, ...]})
                raw = np.asarray(outs[2]).reshape(256, 256).astype(np.float32)
                if raw.min() < -0.5 or raw.max() > 1.5:
                    raw = 1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60)))
                mk = cv2.resize(raw, (cw, ch), interpolation=cv2.INTER_LINEAR) > MASK_THR

                # ---- 连通域筛选：只留含本人骨架点的域 ----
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
                    hit = sum(1 for (px, py) in pts
                              if 0 <= int(py) < ch and 0 <= int(px) < cw and dm[int(py), int(px)])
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
                ma = np.zeros((NS, 2), np.float32); mi = np.zeros((NS, 2), np.float32)
                cn = np.zeros(NS, np.float32)
                union = np.zeros((ch, cw), bool)
                for j, nm in enumerate(NAMES):
                    m = mf.get(nm)
                    if m is None:
                        continue
                    union |= m
                    c_all = int(m.sum())
                    if c_all < 8:
                        continue
                    px = clab[m][:, 1:3].astype(np.float32) - 128.0
                    ma[j] = [px[:, 0].mean(), px[:, 1].mean()]
                    na[j] = c_all
                    sel = m & mk if marea >= MIN_MASK_AREA else np.zeros((ch, cw), bool)
                    c_in = int(sel.sum())
                    if c_in >= MIN_IN_PX:
                        q = clab[sel][:, 1:3].astype(np.float32) - 128.0
                        mi[j] = [q[:, 0].mean(), q[:, 1].mean()]
                        ni[j] = c_in
                    need = SEG_KP[nm]
                    c = min(conf[i] for i in need)
                    cn[j] = c if c >= MIN_CONF else 0.0
                if na.sum() <= 0:
                    continue
                META.append([n, int(e['id']), segi, who, f0, f1, round(bw, 1), round(bh, 1)])
                NA.append(na); NI.append(ni); MA.append(ma); MI.append(mi); CN.append(cn)
                DET.append([marea, int(union.sum()), int((union & mk).sum()), cw, ch, ncomp])
                if marea < MIN_MASK_AREA:
                    nfail += 1
        n += 1
        if n % 500 == 0:
            print('  帧 %d / %d' % (n, len(ROWS)), flush=True)
    cap.release()

    np.savez_compressed(OUT, meta=np.array(META, np.int32), na=np.stack(NA), ni=np.stack(NI),
                        ma=np.stack(MA), mi=np.stack(MI), cn=np.stack(CN),
                        det=np.array(DET, np.float32),
                        names=np.array(NAMES), var=VAR, thr=MASK_THR,
                        crop_expand=CROP_EXPAND, min_conf=MIN_CONF)
    print('已写', OUT.name, '样本 %d  mask 失败 %d (%.1f%%)'
          % (len(META), nfail, 100.0 * nfail / max(1, len(META))))


if __name__ == '__main__':
    main()
