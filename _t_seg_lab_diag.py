# -*- coding: utf-8 -*-
"""34 段掩膜里到底采到了什么颜色：把 L 也打出来（2026-12-09 23:1x）

用户观感（12-09 23:0x）：
  「骨架颜色相比原图差别很大。例如张华，短裤是黑色的，膝盖附近是白色的护膝，鞋子是白色的，
    然而骨架中从髋到脚几乎全是灰色的。」
  「上肢非常容易被躯干污染。例如吴，手臂就不像其他人一样的肉色，而是偏粉红。」

假设：骨架图固定 L=128 只画 (a,b) —— 黑短裤的 a,b≈0、白护膝/白鞋的 a,b 也≈0，
两者在 (a,b) 平面上重合，于是全画成中性灰。**亮度 L 被整套流程丢掉了**（从未进过指纹）。

本脚本只做诊断，不改任何口径：
  对每个人、每个段，抽 N 帧，统计段掩膜内的 L / a / b（中位 + 跨帧四分位距），
  再和掩膜实际覆盖面一起出图，看「采到的颜色」与「原图那个部位」对不对得上。

只读：annot.mp4 / pose_tracks / identity_labels。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
PAD = 0.13
NFR = 15

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]
FOOT = [('foot', ANK_L, ANK_R, 2)]

NAMES = ['torso%d' % j for j in range(4)]
for base, _, _, _, _, nb in LIMB:
    for side in ('L', 'R'):
        for j in range(nb):
            NAMES.append('%s%s%d' % (base, side, j))
for base, _, _, nb in FOOT:
    for side in ('L', 'R'):
        for j in range(nb):
            NAMES.append('%s%s%d' % (base, side, j))
NAMES += ['head0', 'head1']

LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']

WT = {}
for t_, segs_ in LB['assign'].items():
    for s in segs_:
        w_ = int(s['who'])
        for f_ in range(int(s['f0']), int(s['f1']) + 1):
            WT[(f_, w_)] = int(t_)

BYW = {}
for t_, segs_ in LB['assign'].items():
    for s in segs_:
        if int(s['f1']) - int(s['f0']) + 1 >= 20:
            BYW.setdefault(int(s['who']), []).append((int(s['f0']), int(s['f1'])))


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
    for base, aL, bL, aR, bR, nb in LIMB:
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            if a not in P or b not in P:
                continue
            for j in range(nb):
                p0 = lerp(P[a], P[b], j / float(nb))
                p1 = lerp(P[a], P[b], (j + 1) / float(nb))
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
            if xb - xa < 2 or yb - int(ya) < 2:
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


def pick(w_, n=6):
    """每人前 n 个段中间帧各一帧（够看颜色，不用全片）。"""
    out = []
    for (f0, f1) in BYW.get(w_, [])[:n]:
        out.append((f0 + f1) // 2)
    return out


def run(name_list):
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    for nm in name_list:
        w_ = HN.index(nm)
        frames = pick(w_, 8)
        acc = {k: [] for k in NAMES}
        for n in frames:
            t_ = WT.get((n, w_))
            if t_ is None:
                continue
            det = [x for x in ROWS[n]['dets'] if x['id'] == t_]
            if not det:
                continue
            e = det[0]
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, fr = cap.read()
            if not ok:
                continue
            lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
            H, W = lab.shape[:2]
            bb = e['bbox']
            bwp = (bb[2] - bb[0]) * W; bhp = (bb[3] - bb[1]) * H
            px_, py_ = PAD * bwp, PAD * bhp
            x0 = max(0, int(bb[0] * W - px_)); x1 = min(W, int(bb[2] * W + px_) + 1)
            y0 = max(0, int(bb[1] * H - py_)); y1 = min(H, int(bb[3] * H + py_) + 1)
            clab = lab[y0:y1, x0:x1]
            ch, cw = clab.shape[:2]
            mf = seg_masks(e, x0, y0, cw, ch)
            if not mf:
                continue
            for k, m in mf.items():
                if m.sum() < 8:
                    continue
                v = clab[m].astype(np.float32)
                acc[k].append([np.median(v[:, 0]), np.median(v[:, 1]) - 128.0,
                               np.median(v[:, 2]) - 128.0])
        print('\n=== %s  （%d 帧抽样）===' % (nm, len(frames)))
        print('%-9s %6s %6s %6s %6s %6s  %s' % ('段', 'L中位', 'a中位', 'b中位', 'L跨帧IQR', 'n', 'RGB 近似'))
        for k in NAMES:
            if not acc[k]:
                print('%-9s    —（无数据）' % k)
                continue
            A = np.array(acc[k])
            L, a, b = np.median(A[:, 0]), np.median(A[:, 1]), np.median(A[:, 2])
            iqr = np.percentile(A[:, 0], 75) - np.percentile(A[:, 0], 25)
            bgr = cv2.cvtColor(np.uint8([[[int(np.clip(L, 0, 255)), int(np.clip(a + 128, 0, 255)),
                                           int(np.clip(b + 128, 0, 255))]]]), cv2.COLOR_LAB2BGR)[0, 0]
            print('%-9s %6.1f %+6.1f %+6.1f %6.1f %6d  #%02X%02X%02X'
                  % (k, L, a, b, iqr, len(A), bgr[2], bgr[1], bgr[0]))
    cap.release()


if __name__ == '__main__':
    run(sys.argv[1:] or ['张华', '吴'])
