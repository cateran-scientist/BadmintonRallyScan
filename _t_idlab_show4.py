# -*- coding: utf-8 -*-
"""把 62.3°（同人最大）与 37.7°（异人同场最小）这 4 段样本画出来。

每个样本一张图，三格：
  ① 原图（框内放大，不加任何东西 —— 给人眼判衣着）
  ② 掩膜取色（34 段掩膜按该帧实测颜色半透明着色 + 细骨架）
  ③ 标准骨架色度卡（固定比例的直立骨架，34 段按「段级指纹」上色）

只读：annot.mp4 / pose_tracks / identity_labels / chroma 缓存。
"""
import json
import math
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
PAD = 0.13          # 显示留白（掩膜几何只跟 bbox 走，不影响取色）
CAP = 200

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
NS = len(NAMES)
SEG_KP = {}
for j in range(4):
    SEG_KP['torso%d' % j] = (SHO_L, SHO_R, HIP_L, HIP_R)
for base, aL, bL, aR, bR, nb in LIMB:
    for side, a, b in (('L', aL, bL), ('R', aR, bR)):
        for j in range(nb):
            SEG_KP['%s%s%d' % (base, side, j)] = (a, b)
for side, a in (('L', ANK_L), ('R', ANK_R)):
    for j in range(2):
        SEG_KP['foot%s%d' % (side, j)] = (a,)
for j in range(2):
    SEG_KP['head%d' % j] = (NOSE, EYE_L, EYE_R, EAR_L, EAR_R)


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def seg_masks(e, x0, y0, w, h):
    """生产口径（照抄 _t_chroma_agg.py / _t_chroma_idlab_stats.py，一个字没改）。"""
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


# ---------------- 缓存 & 标签 ----------------
z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META, MEAN, CNT, CONF = z['meta'], z['mean'], z['cnt'], z['conf']
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
MODEL = json.load(open(ROOT / 'sig' / 'chroma_idlab_model.json', encoding='utf-8'))
SIGMA = np.array(MODEL['sigma'], np.float64)
TH = MODEL['threshold']

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0)
    Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


SEG = {}


def build(t, s):
    ks0 = np.array(sorted(key[(t, s)]))
    ks = ks0.copy()
    if len(ks) > CAP:
        ks = ks[np.linspace(0, len(ks) - 1, CAP).astype(int)]
    V = MEAN[ks].reshape(len(ks), NS * 2)
    Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
    Vf = np.where(Wc > 0, V, np.nan)
    cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
    fp = wmedian_cols(np.where(Wc > 0, V, cm), Wc).astype(np.float64)
    return dict(ks=ks, fp=fp, segi=s, f0=int(f0a[ks0[0]]), f1=int(f1a[ks0[0]]), who=int(who[ks0[0]]))


TARGETS = [  # (tid, f0, tag, 对手, 标签)
    (28, 2997, 'A', '#43 5084–5099', '同人 · cici'),
    (43, 5084, 'A', '#28 2997–3025', '同人 · cici'),
    (1, 0, 'B', '#3 0–311', '异人 · 郭'),
    (3, 0, 'B', '#1 0–556', '异人 · 梁'),
]

for (t, f0, tag, other, lab) in TARGETS:
    s = [ss for (tt, ss) in key if tt == t and int(f0a[key[(tt, ss)][0]]) == f0][0]
    SEG[t] = build(t, s)


def ang(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return float('nan')
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv)))))


def wdist(u, v):
    return float(np.sqrt((((u - v) ** 2) / SIGMA ** 2).sum()))


A = ang(SEG[28]['fp'], SEG[43]['fp']); B = ang(SEG[1]['fp'], SEG[3]['fp'])
print('复核：同人 #28/#43 %.1f°（白化 %.2f）；异人 #1/#3 %.1f°（白化 %.2f）'
      % (A, wdist(SEG[28]['fp'], SEG[43]['fp']), B, wdist(SEG[1]['fp'], SEG[3]['fp'])))

# ---------------- 字体 ----------------
F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_title = ImageFont.truetype(FB, 30)
f_sub = ImageFont.truetype(F, 19)
f_head = ImageFont.truetype(FB, 20)
f_leg = ImageFont.truetype(F, 14)
f_legb = ImageFont.truetype(FB, 15)
f_foot = ImageFont.truetype(F, 17)

PW, PH = 400, 500
GAP = 16
X0 = 16
LEGX, LEGY = 1264, 120
LEGCW, LEGRH, LEGCOL = 176, 28, 2
CANW, CANH = 1620, 740

PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))


def lab2bgr(L, a, b):
    px = np.uint8([[[int(np.clip(L, 0, 255)), int(np.clip(a + 128, 0, 255)),
                     int(np.clip(b + 128, 0, 255))]]])
    return tuple(int(x) for x in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


def pick_frame(t, ks):
    """段内挑一帧：有效段数最多 → 置信度和最大 → 靠近段中。"""
    best = None
    mid = int(np.median(ks))
    for k in ks:
        n = int(frame[k])
        e = [x for x in ROWS[n]['dets'] if x['id'] == t]
        if not e:
            continue
        e = e[0]
        kp = e.get('kpts') or []
        if len(kp) < 17:
            continue
        good = sum(1 for i in range(17) if kp[i][2] >= MIN_CONF)
        sc = sum(float(kp[i][2]) for i in range(17) if kp[i][2] >= MIN_CONF)
        val = (good, sc, -abs(n - mid))
        if best is None or val > best[0]:
            best = (val, n, e)
    return best[1], best[2]


def canon_masks(w, h):
    """固定比例的直立骨架（标准化），几何规则同生产掩膜。"""
    fx = lambda x: x * w
    fy = lambda y: y * h
    P = {NOSE: (fx(.500), fy(.118)), EYE_L: (fx(.474), fy(.104)), EYE_R: (fx(.526), fy(.104)),
         EAR_L: (fx(.450), fy(.108)), EAR_R: (fx(.550), fy(.108)),
         SHO_L: (fx(.400), fy(.235)), SHO_R: (fx(.600), fy(.235)),
         ELB_L: (fx(.340), fy(.370)), ELB_R: (fx(.660), fy(.370)),
         WRI_L: (fx(.300), fy(.505)), WRI_R: (fx(.700), fy(.505)),
         HIP_L: (fx(.443), fy(.505)), HIP_R: (fx(.557), fy(.505)),
         KNE_L: (fx(.435), fy(.720)), KNE_R: (fx(.565), fy(.720)),
         ANK_L: (fx(.430), fy(.915)), ANK_R: (fx(.570), fy(.915))}
    bw = 0.20 * w
    r = max(3, int(round(bw * 0.09)))
    out = {}
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        poly = np.array([lerp(P[SHO_L], P[HIP_L], t0), lerp(P[SHO_R], P[HIP_R], t0),
                         lerp(P[SHO_R], P[HIP_R], t1), lerp(P[SHO_L], P[HIP_L], t1)], np.int32)
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [poly], 1)
        out['torso%d' % j] = m.astype(bool)
    for base, aL, bL, aR, bR, nb in LIMB:
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            for j in range(nb):
                p0 = lerp(P[a], P[b], j / float(nb)); p1 = lerp(P[a], P[b], (j + 1) / float(nb))
                m = np.zeros((h, w), np.uint8)
                cv2.line(m, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))), 1, thickness=2 * r)
                out['%s%s%d' % (base, side, j)] = m.astype(bool)
    rf = max(3, int(round(bw * 0.06)))
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        ax, ay = P[a]
        for j, (ya, yb) in enumerate(((ay - 1.3 * rf, ay), (ay, ay + 1.8 * rf))):
            xa, xb = int(round(ax - rf)), int(round(ax + rf))
            m = np.zeros((h, w), np.uint8)
            m[max(0, int(ya)):max(0, int(yb)), max(0, xa):max(0, xb)] = 1
            out['foot%s%d' % (side, j)] = m.astype(bool)
    cx, cy = int(P[NOSE][0]), int(P[NOSE][1])
    rr = max(4, int(round(0.82 * h * 0.06)))
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (cx, cy), rr, 1, -1)
    mb = m.astype(bool); yy = np.arange(h)[:, None]
    out['head0'] = mb & (yy < cy - rr * 0.35)
    out['head1'] = mb & (yy >= cy - rr * 0.35)
    return out, P, r


def skeleton(canvas, e, x0, y0, s, col, th):
    """细骨架（真实姿态）。s = 缩放。"""
    kp = e.get('kpts')
    P = {i: ((kp[i][0] * VW - x0) * s, (kp[i][1] * VH - y0) * s) for i in range(17) if kp[i][2] >= MIN_CONF}
    edges = [(SHO_L, SHO_R), (SHO_L, HIP_L), (SHO_R, HIP_R), (HIP_L, HIP_R),
             (SHO_L, ELB_L), (ELB_L, WRI_L), (SHO_R, ELB_R), (ELB_R, WRI_R),
             (HIP_L, KNE_L), (KNE_L, ANK_L), (HIP_R, KNE_R), (KNE_R, ANK_R)]
    for a, b in edges:
        if a in P and b in P:
            cv2.line(canvas, (int(P[a][0]), int(P[a][1])), (int(P[b][0]), int(P[b][1])), col, th, cv2.LINE_AA)
    for i, p in P.items():
        if i <= 4:
            cv2.circle(canvas, (int(p[0]), int(p[1])), max(2, th + 1), col, -1, cv2.LINE_AA)


for (t, f0, tag, other, lab) in TARGETS:
    S = SEG[t]
    n, e = pick_frame(t, S['ks'])
    w_used = S['who']
    f0u, f1u = S['f0'], S['f1']
    OTHER = {28: 43, 43: 28, 1: 3, 3: 1}
    fp_o = SEG[OTHER[t]]['fp']
    FP2 = S['fp'].reshape(NS, 2)

    bb = e['bbox']
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    assert ok, n
    labimg = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    H, W = labimg.shape[:2]
    bwp = (bb[2] - bb[0]) * W; bhp = (bb[3] - bb[1]) * H
    px_ = 0.14 * bwp; py_ = 0.05 * bhp
    x0 = max(0, int(bb[0] * W - px_)); x1 = min(W, int(bb[2] * W + px_) + 1)
    y0 = max(0, int(bb[1] * H - py_)); y1 = min(H, int(bb[3] * H + py_) + 1)
    crop_bgr = fr[y0:y1, x0:x1].copy()
    crop_lab = labimg[y0:y1, x0:x1]
    ch, cw = crop_bgr.shape[:2]
    mf = seg_masks(e, x0, y0, cw, ch)

    # 该帧实测每段颜色（L,a,b 均值）
    inst = {}
    for nm, m in mf.items():
        if m.sum() < 8:
            continue
        px = crop_lab[m]
        inst[nm] = (float(px[:, 0].mean()), float(px[:, 1].mean()) - 128, float(px[:, 2].mean()) - 128,
                    int(m.sum()))

    sc = min(PW / cw, PH / ch)
    pw, ph = int(round(cw * sc)), int(round(ch * sc))
    ox, oy = (PW - pw) // 2, (PH - ph) // 2

    # --- ① 原图 ---
    p1 = cv2.resize(crop_bgr, (pw, ph), interpolation=cv2.INTER_CUBIC)

    # --- ② 掩膜取色 ---
    p2 = p1.copy()
    for nm in NAMES:
        if nm not in inst:
            continue
        L, a, b, nc = inst[nm]
        col = np.array(lab2bgr(L, a, b), np.uint8)
        mr = cv2.resize(mf[nm].astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST).astype(bool)
        if mr.sum() < 4:
            continue
        p2[mr] = (0.45 * p2[mr].astype(np.float32) + 0.55 * col.astype(np.float32)).astype(np.uint8)
    sk = p2.copy()
    skeleton(sk, e, x0, y0, sc, (255, 255, 255), 1)
    p2 = (0.65 * p2.astype(np.float32) + 0.35 * sk.astype(np.float32)).astype(np.uint8)

    # --- ③ 标准骨架色度卡 ---
    cm, CP, _ = canon_masks(PW, PH)
    p3 = np.full((PH, PW, 3), 20, np.uint8)
    for nm in NAMES:
        v = FP2[NAMES.index(nm)]
        if not np.isfinite(v).all() or (abs(v[0]) < 1e-6 and abs(v[1]) < 1e-6):
            continue
        col = np.array(lab2bgr(128, float(v[0]), float(v[1])), np.uint8)
        p3[cm[nm]] = col
    # 骨架线
    edges = [(SHO_L, SHO_R), (SHO_L, HIP_L), (SHO_R, HIP_R), (HIP_L, HIP_R),
             (SHO_L, ELB_L), (ELB_L, WRI_L), (SHO_R, ELB_R), (ELB_R, WRI_R),
             (HIP_L, KNE_L), (KNE_L, ANK_L), (HIP_R, KNE_R), (KNE_R, ANK_R)]
    for a_, b_ in edges:
        cv2.line(p3, (int(CP[a_][0]), int(CP[a_][1])), (int(CP[b_][0]), int(CP[b_][1])),
                 (70, 70, 70), 1, cv2.LINE_AA)
    for i, p in CP.items():
        cv2.circle(p3, (int(p[0]), int(p[1])), 3, (200, 200, 200), -1, cv2.LINE_AA)

    # ---------------- 拼版 ----------------
    canvas = np.full((CANH, CANW, 3), 14, np.uint8)
    panels = [(X0, 100), (X0 + PW + GAP, 100), (X0 + 2 * (PW + GAP), 100)]
    for (txx, tyy), img in zip(panels, (p1, p2, p3)):
        ih, iw = img.shape[:2]
        yy = tyy + (PH - ih) // 2
        xx = txx + (PW - iw) // 2
        canvas[yy:yy + ih, xx:xx + iw] = img
        cv2.rectangle(canvas, (txx, tyy), (txx + PW - 1, tyy + PH - 1), (48, 48, 48), 1)

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb)
    d = ImageDraw.Draw(im)

    # 标题
    col_tag = (232, 178, 92) if tag == 'B' else (120, 200, 255)
    title = '#%d · %s · 帧 %d–%d · %s' % (t, lab.split(' · ')[-1], f0u, f1u, lab.split(' · ')[0])
    d.text((16, 12), title, font=f_title, fill=(238, 238, 238))
    dd = A if tag == 'A' else B
    sub = '对照 %s   ·   整条 68 维夹角 %.1f°   ·   白化欧氏 d = %.2f（阈值 %.2f）' % (
        other, dd, wdist(S['fp'], fp_o), TH)
    d.text((16, 48), sub, font=f_sub, fill=col_tag)

    heads = ['① 原图（框内，放大 %.1fx）' % sc, '② 掩膜取色（该帧实测 · 半透明）', '③ 标准骨架色度（段级指纹）']
    for (txx, tyy), hd in zip(panels, heads):
        d.text((txx + 4, tyy - 26), hd, font=f_head, fill=(200, 200, 200))

    # 图例：34 段（色块 + 名 + a,b）
    d.text((LEGX, 70), '图例 · 34 段 (a, b)', font=f_head, fill=(200, 200, 200))
    d.text((LEGX, 98), '段级指纹 = 跨帧置信度加权中值', font=f_leg, fill=(150, 150, 150))
    for i, nm in enumerate(NAMES):
        cx_ = LEGX + (i // 17) * LEGCW
        cy_ = LEGY + (i % 17) * LEGRH
        v = FP2[i]
        okk = np.isfinite(v).all() and not (abs(v[0]) < 1e-6 and abs(v[1]) < 1e-6)
        sw = lab2bgr(128, float(v[0]), float(v[1])) if okk else (40, 40, 40)
        d.rectangle([cx_, cy_ + 6, cx_ + 16, cy_ + 22], fill=(sw[2], sw[1], sw[0]), outline=(80, 80, 80))
        txt = '%s  %+.1f, %+.1f' % (nm, v[0], v[1]) if okk else '%s  —' % nm
        d.text((cx_ + 22, cy_ + 4), txt, font=f_leg, fill=(210, 210, 210) if okk else (110, 110, 110))

    # 脚注：弱色段数
    nweak = int(sum(1 for i in range(NS) if np.isfinite(FP2[i]).all()
                    and math.hypot(FP2[i][0], FP2[i][1]) < 5))
    nvalid = int(sum(1 for i in range(NS) if np.isfinite(FP2[i]).all()
                     and not (abs(FP2[i][0]) < 1e-6 and abs(FP2[i][1]) < 1e-6)))
    foot = ('取帧 %d（段内有效段最多的一帧，共 %d 帧）· 段内有效段 %d/%d · 模长 <5（≈灰，方向无意义）的 %d 段'
            % (n, len(S['ks']), nvalid, NS, nweak))
    d.text((16, 618), foot, font=f_foot, fill=(170, 170, 170))
    foot2 = ('说明：①不加任何标注，供肉眼判衣着；②每段掩膜用该帧实测颜色着色；③固定比例直立骨架，'
             '每段填的是段级指纹（L 取 128，只显示 (a,b)）。')
    d.text((16, 648), foot2, font=f_foot, fill=(130, 130, 130))
    d.text((16, 678), '③ 里 L 固定取 128，所以暗色衣服（a,b≈0）会显示成灰 —— 这正是「暗色靠色度分不开」的样子。',
           font=f_foot, fill=(130, 130, 130))

    out = ROOT / 'sig' / ('idlab_show_%d_%s.png' % (t, '%.1f' % dd))
    im.save(out)
    print('已写', out.name, '帧', n, 'who', HN[w_used] if w_used >= 0 else '?',
          '夹角 %.1f 白化 %.2f 弱色段 %d' % (dd, wdist(S['fp'], fp_o), nweak))

cap.release()
