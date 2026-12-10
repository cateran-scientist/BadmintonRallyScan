# -*- coding: utf-8 -*-
"""每个人的「原型卡片」：标准骨架着色 + 喂给它的训练帧。

用户要求（12-09 22:0x）：「你把每个人的标准骨架着色图及其训练图片（20 帧）给我看看」

每人一张 PNG：
  左：34 段标准骨架（直立固定比例），每段填「该人原型」的 (a,b)
  中：34 段数值图例（a, b）
  右：训练帧缩略图（≤24 张）—— 原图上叠该帧 34 段掩膜的细轮廓 + 22% 半透明填充

★ 追踪号有两版：色度缓存 `chroma_idlab_stats` 里的 tid 是 12-09 17:00 重编号**之前**的，
  而 `pose_tracks` / `identity_labels` 已是新号。本脚本用「帧 + 人」建映射
  （18555 条、零冲突）把两边对上；否则会取到别人的框（上一版就是这么崩的）。

另出一张：6 人原型互距矩阵（白化欧氏，阈值 13.96）。

只读：annot.mp4 / pose_tracks / identity_labels / chroma_idlab_stats 缓存。
"""
import json
import math
import collections
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
PAD = 0.13
CAP = 200
MIN_SEG = 20
N_TILE = 20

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

F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_title = ImageFont.truetype(FB, 29)
f_sub = ImageFont.truetype(F, 18)
f_head = ImageFont.truetype(FB, 18)
f_leg = ImageFont.truetype(F, 15)
f_tile = ImageFont.truetype(F, 13)
f_foot = ImageFont.truetype(F, 15)

z = np.load(ROOT / 'sig' / ('chroma_idlab_stats_%s.npz' % VAR), allow_pickle=True)
META, MEAN, CONF = z['meta'], z['mean'], z['conf']
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
MODEL = json.load(open(ROOT / 'sig' / 'chroma_idlab_model.json', encoding='utf-8'))
SIGMA = np.array(MODEL['sigma'], np.float64)
# 阈值用 §30B.6 定稿的 13.96（严格交叉验证 20 帧口径的等错误点）。
# 注意 sig/chroma_idlab_model.json 里的 14.25 是「严格口径之前」的旧值，尚未回写。
TH = 13.96
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']
FPS = float(PT['fps'])

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

# --- 帧+人 → 当前追踪号（缓存是新号之前算的） ---
WT = {}
for t_, segs in LB['assign'].items():
    for s in segs:
        w_ = int(s['who'])
        for f_ in range(int(s['f0']), int(s['f1']) + 1):
            WT[(f_, w_)] = int(t_)


def wmedian_cols(V, W):
    o = np.argsort(V, axis=0)
    Vs = np.take_along_axis(V, o, 0); Ws = np.take_along_axis(W, o, 0)
    cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
    idx = np.clip((cw < half).sum(0), 0, V.shape[0] - 1)
    return Vs[idx, np.arange(V.shape[1])]


def build(ks):
    ks = np.array(sorted(ks))
    if len(ks) > CAP:
        ks = ks[np.linspace(0, len(ks) - 1, CAP).astype(int)]
    V = MEAN[ks].reshape(len(ks), NS * 2)
    Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
    Vf = np.where(Wc > 0, V, np.nan)
    cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
    return wmedian_cols(np.where(Wc > 0, V, cm), Wc).astype(np.float64)


segs_all = []
for (t, s), ks in key.items():
    if len(ks) < MIN_SEG:
        continue
    k0 = sorted(ks)[0]
    w_ = int(who[k0])
    tids = collections.Counter(WT.get((int(frame[k]), w_)) for k in ks)
    tids.pop(None, None)
    newt = tids.most_common(1)[0][0] if tids else None
    segs_all.append(dict(old=t, new=newt, seg=s, who=w_, f0=int(f0a[k0]), f1=int(f1a[k0]),
                         ks=np.array(sorted(ks)), fp=build(ks)))
segs_all.sort(key=lambda x: (x['who'], x['f0']))
by_who = {}
for sx in segs_all:
    by_who.setdefault(sx['who'], []).append(sx)

PROTO = {}
PROTOV = {}
for w_, v in by_who.items():
    M = np.stack([sx['fp'] for sx in v])
    med = np.median(M, 0)
    zero_frac = (np.abs(M) < 1e-9).mean(0)
    PROTOV[w_] = zero_frac <= 0.5          # 过半段缺这个部位 ⇒ 该维不算
    PROTO[w_] = np.where(PROTOV[w_], med, 0.0)


def wdist(u, v):
    return float(np.sqrt((((u - v) ** 2) / SIGMA ** 2).sum()))


def pdist(u, v, vu, vv):
    """只在两人都有效的维上算，再按 68/k 折算回 68 维尺度（与评估脚本同规则）。"""
    m = vu & vv
    k = int(m.sum())
    if k < 8:
        return float('nan')
    return float(np.sqrt((((u[m] - v[m]) ** 2) / SIGMA[m] ** 2).sum() * (68.0 / k)))


def lab2bgr(L, a, b):
    px = np.uint8([[[int(np.clip(L, 0, 255)), int(np.clip(a + 128, 0, 255)),
                     int(np.clip(b + 128, 0, 255))]]])
    return tuple(int(x) for x in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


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


def canon(w, h):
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
    return out, P


def mmss(fi):
    sec = fi / FPS
    m = int(sec // 60)
    return '%d:%05.2f' % (m, sec - 60 * m)


def pick_frame(w_, ks, near=None):
    """在给定帧集合里挑一帧；用「帧+人」查出当前追踪号再取 det。

    near 给定时，只在「离 near 最近的一批帧」里挑（±12% 段长，至少 ±3 帧），
    否则质量项会把所有 pick 都吸到同一帧上（上一版 4 张图长得一模一样）。
    """
    best = None
    mid = int(near) if near is not None else int(np.median(ks))
    ks_use = ks
    if near is not None and len(ks) > 6:
        tol = max(3, int(0.12 * len(ks)))
        near_ks = ks[np.abs(ks - int(near)) <= tol]
        if len(near_ks):
            ks_use = near_ks
    for k in ks_use:
        n = int(frame[k])
        nt = WT.get((n, w_))
        if nt is None:
            continue
        cand = [x for x in ROWS[n]['dets'] if x['id'] == nt]
        if not cand:
            continue
        e = cand[0]
        kp = e.get('kpts') or []
        if len(kp) < 17:
            continue
        good = sum(1 for i in range(17) if kp[i][2] >= MIN_CONF)
        sc = sum(float(kp[i][2]) for i in range(17) if kp[i][2] >= MIN_CONF)
        val = (good, sc, -abs(n - mid))
        if best is None or val > best[0]:
            best = (val, n, e)
    return (best[1], best[2]) if best else (None, None)


CANW, CANH = 1920, 1165
SW, SH = 340, 600
SX, SY = 24, 100
LGX, LGY = 384, 104
LGCW, LGPH = 176, 30
TX0, TY0 = 752, 100
TW, THT = 220, 212
TCAP = 28
TGX, TGY = 8, 6

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))


def render_tile(w_, n, e):
    bb = e['bbox']
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    if not ok:
        return None
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    H, W = lab.shape[:2]
    bwp = (bb[2] - bb[0]) * W; bhp = (bb[3] - bb[1]) * H
    px_ = PAD * bwp; py_ = PAD * bhp
    x0 = max(0, int(bb[0] * W - px_)); x1 = min(W, int(bb[2] * W + px_) + 1)
    y0 = max(0, int(bb[1] * H - py_)); y1 = min(H, int(bb[3] * H + py_) + 1)
    crop = fr[y0:y1, x0:x1].copy()
    cl = lab[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    mf = seg_masks(e, x0, y0, cw, ch)
    sc = min((TW - 4) / cw, (THT - 4) / ch)
    pw, ph = int(round(cw * sc)), int(round(ch * sc))
    img = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_CUBIC)
    tile = np.full((THT, TW, 3), 24, np.uint8)
    ox, oy = (TW - pw) // 2, (THT - ph) // 2
    tile[oy:oy + ph, ox:ox + pw] = img
    if mf:
        sub = tile[oy:oy + ph, ox:ox + pw]
        for nm in NAMES:
            m = mf.get(nm)
            if m is None or m.sum() < 8:
                continue
            v = cl[m]
            col = lab2bgr(v[:, 0].mean(), v[:, 1].mean() - 128, v[:, 2].mean() - 128)
            mr = cv2.resize(m.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST).astype(bool)
            if mr.sum() < 4:
                continue
            sub[mr] = (0.78 * sub[mr].astype(np.float32) + 0.22 * np.array(col, np.float32)).astype(np.uint8)
            cs, _ = cv2.findContours(mr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(sub, cs, -1, col, 1, cv2.LINE_AA)
    return tile


def person_card(w_):
    v = by_who[w_]
    proto = PROTO[w_]
    nfr = sum(len(sx['ks']) for sx in v)
    others = [(pdist(proto, PROTO[o], PROTOV[w_], PROTOV[o]), o) for o in PROTO if o != w_]
    others.sort()
    near_d, near_w = others[0]

    canvas = np.full((CANH, CANW, 3), 15, np.uint8)

    cm, CP = canon(SW, SH)
    sk = np.full((SH, SW, 3), 22, np.uint8)
    for i, nm in enumerate(NAMES):
        a, b = proto[2 * i], proto[2 * i + 1]
        sk[cm[nm]] = (74, 74, 74) if (abs(a) < 1e-9 and abs(b) < 1e-9) else lab2bgr(128, a, b)
    edges = [(SHO_L, SHO_R), (SHO_L, HIP_L), (SHO_R, HIP_R), (HIP_L, HIP_R),
             (SHO_L, ELB_L), (ELB_L, WRI_L), (SHO_R, ELB_R), (ELB_R, WRI_R),
             (HIP_L, KNE_L), (KNE_L, ANK_L), (HIP_R, KNE_R), (KNE_R, ANK_R)]
    for a_, b_ in edges:
        cv2.line(sk, (int(CP[a_][0]), int(CP[a_][1])), (int(CP[b_][0]), int(CP[b_][1])),
                 (52, 52, 52), 1, cv2.LINE_AA)
    canvas[SY:SY + SH, SX:SX + SW] = sk
    cv2.rectangle(canvas, (SX, SY), (SX + SW - 1, SY + SH - 1), (52, 52, 52), 1)

    for i, nm in enumerate(NAMES):
        cx_ = LGX + (i // 17) * LGCW
        cy_ = LGY + (i % 17) * LGPH
        a, b = proto[2 * i], proto[2 * i + 1]
        okk = not (abs(a) < 1e-9 and abs(b) < 1e-9)
        col = lab2bgr(128, a, b) if okk else (44, 44, 44)
        cv2.rectangle(canvas, (cx_, cy_ + 5), (cx_ + 17, cy_ + 21), col, -1)
        cv2.rectangle(canvas, (cx_, cy_ + 5), (cx_ + 17, cy_ + 21), (80, 80, 80), 1)

    # 分配训练帧：每段 1 张，余量给最长的段
    # ★ 不能用 tid 当键：同一个 tid 可能有多段（如 #2 有 2 段），会重复计数
    alloc = [1] * len(v)
    rest = max(0, N_TILE - len(v))
    order = sorted(range(len(v)), key=lambda i: -len(v[i]['ks']))
    for j in range(rest):
        alloc[order[j % len(order)]] += 1

    tiles = []
    for si_, sx in enumerate(v):
        n_take = min(alloc[si_], max(1, len(sx['ks']) // 6))
        ks = sx['ks']
        if n_take == 1:
            picks = [int(np.median(ks))]
        else:
            pos = np.linspace(0.06, 0.94, n_take) * (len(ks) - 1)
            picks = [int(ks[int(round(p))]) for p in pos]
        for p in picks:
            n, e = pick_frame(sx['who'], ks, near=p)
            if e is None:
                continue
            im = render_tile(sx['who'], n, e)
            if im is None:
                continue
            tiles.append((im, '#%s  %s–%s  %d帧' % (sx['new'] if sx['new'] else sx['old'],
                                                   mmss(sx['f0']), mmss(sx['f1']), len(ks))))

    for i, (im, _) in enumerate(tiles):
        r_, c_ = divmod(i, 5)
        tx = TX0 + c_ * (TW + TGX)
        ty = TY0 + r_ * (THT + TCAP + TGY)
        canvas[ty:ty + THT, tx:tx + TW] = im
        cv2.rectangle(canvas, (tx, ty), (tx + TW - 1, ty + THT - 1), (56, 56, 56), 1)

    im_p = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im_p)
    name = HN[w_] if 0 <= w_ < len(HN) else '?'
    d.text((24, 12), '%s · 原型（34 段色度）· %d 段 / %d 帧' % (name, len(v), nfr),
           font=f_title, fill=(238, 238, 238))
    d.text((24, 50), '最近的人 %s  %.2f（阈值 %.2f）   ·   段 = 人标里同一人连续的一段（≥%d 帧才参与）'
           % (HN[near_w], near_d, TH, MIN_SEG), font=f_sub,
           fill=(150, 195, 235) if near_d > TH else (240, 165, 115))

    d.text((SX, 76), '① 标准骨架（每段填原型 a,b，L=128）', font=f_head, fill=(205, 205, 205))
    d.text((LGX, 76), '② 34 段数值（a, b）', font=f_head, fill=(205, 205, 205))
    for i, nm in enumerate(NAMES):
        cx_ = LGX + (i // 17) * LGCW
        cy_ = LGY + (i % 17) * LGPH
        a, b = proto[2 * i], proto[2 * i + 1]
        okk = not (abs(a) < 1e-9 and abs(b) < 1e-9)
        d.text((cx_ + 22, cy_ + 3), '%s  %+.1f,%+.1f' % (nm, a, b) if okk else '%s  —' % nm,
               font=f_leg, fill=(206, 206, 206) if okk else (108, 108, 108))

    d.text((TX0, 76), '③ 训练帧 %d 张（原图 + 该帧 34 段轮廓；细线=采样边界，淡填充=采到的平均色）'
           % len(tiles), font=f_head, fill=(205, 205, 205))
    for i, (im, cap_t) in enumerate(tiles):
        r_, c_ = divmod(i, 5)
        tx = TX0 + c_ * (TW + TGX)
        ty = TY0 + r_ * (THT + TCAP + TGY)
        d.text((tx + 2, ty + THT + 5), cap_t, font=f_tile, fill=(186, 186, 186))

    nweak = int(sum(1 for i in range(NS)
                    if not (abs(proto[2 * i]) < 1e-9 and abs(proto[2 * i + 1]) < 1e-9)
                    and math.hypot(proto[2 * i], proto[2 * i + 1]) < 5))
    nval = int(sum(1 for i in range(NS)
                   if not (abs(proto[2 * i]) < 1e-9 and abs(proto[2 * i + 1]) < 1e-9)))
    d.text((24, CANH - 60),
           '34 段里可用 %d 段，其中 %d 段模长 <5（≈灰）—— L=128 时显示为灰，正是「靠色度分不开」的样子。'
           % (nval, nweak), font=f_foot, fill=(168, 168, 168))
    d.text((24, CANH - 32),
           '训练帧上的彩线是生产几何下的 34 段掩膜边界（线宽 18% 框宽、脚 6%、头圆 6%、关键点置信度门 0.30）。',
           font=f_foot, fill=(126, 126, 126))

    out = ROOT / 'sig' / ('idlab_person_%s.png' % name)
    im_p.save(out)
    print('已写 %-28s %2d 段 %5d 帧 %2d 张 | 最近 %s %.2f'
          % (out.name, len(v), nfr, len(tiles), HN[near_w], near_d))


for w_ in sorted(by_who):
    person_card(w_)
cap.release()

# ---------- 6 人原型互距 ----------
ws = sorted(PROTO)
n = len(ws)
CW, CH = 118, 88
MX, MY = 190, 160
MW, MH = MX + n * CW + 40, MY + n * CH + 190
canvas = np.full((MH, MW, 3), 16, np.uint8)
vals = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        vals[i, j] = 0.0 if i == j else pdist(PROTO[ws[i]], PROTO[ws[j]], PROTOV[ws[i]], PROTOV[ws[j]])
vmax = max(30.0, float(vals.max()))


def heat(t):
    t = min(1.0, max(0.0, t))
    stops = [(0.0, (44, 30, 26)), (0.45, (110, 74, 30)), (0.74, (40, 150, 195)), (1.0, (90, 215, 250))]
    for k in range(len(stops) - 1):
        t0, c0 = stops[k]; t1, c1 = stops[k + 1]
        if t <= t1:
            u = (t - t0) / max(1e-6, t1 - t0)
            return tuple(int(c0[q] + (c1[q] - c0[q]) * u) for q in range(3))
    return stops[-1][1]


for i in range(n):
    for j in range(n):
        x = MX + j * CW; y = MY + i * CH
        v = vals[i, j]
        col = (26, 26, 26) if i == j else heat(v / vmax)
        cv2.rectangle(canvas, (x + 2, y + 2), (x + CW - 4, y + CH - 4), col, -1)
        if i != j and v <= TH:
            cv2.rectangle(canvas, (x + 2, y + 2), (x + CW - 4, y + CH - 4), (70, 70, 240), 2)

im_p = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
d = ImageDraw.Draw(im_p)
f_t2 = ImageFont.truetype(FB, 27)
f_c = ImageFont.truetype(FB, 20)
f_v = ImageFont.truetype(F, 17)
d.text((24, 16), '6 人原型互距（白化欧氏，68 维；越小越像）', font=f_t2, fill=(238, 238, 238))
d.text((24, 52), '红框 = 距离 ≤ 阈值 %.2f，会被判成同一个人。阈值是严格交叉验证的等错误点（EER 1.4%%）。' % TH,
       font=f_foot, fill=(162, 162, 162))
d.text((24, 76), '郭只有 1 段，它的原型就是那一段本身（没有「同人多段」可平均），所以那一行/列最不可靠。',
       font=f_foot, fill=(140, 140, 140))
n_red = int(((vals <= TH) & (~np.eye(n, dtype=bool))).sum())
d.text((24, MH - 54), '红框 %d 个（%d 对人）。原型层面 6 人两两最小 %.2f —— 但这只是「每人取中位」，'
       '个体段之间的最远距离可达 22（见 §31.7 的区分度表）。'
       % (n_red, n * (n - 1), off.min() if (off := vals[~np.eye(n, dtype=bool)]).size else float('nan')),
       font=f_foot, fill=(150, 150, 150))
for i, w_ in enumerate(ws):
    d.text((26, MY + i * CH + CH // 2 - 12), HN[w_], font=f_c, fill=(225, 225, 225))
    d.text((MX + i * CW + 8, MY - 32), HN[w_], font=f_c, fill=(225, 225, 225))
for i in range(n):
    for j in range(n):
        if i == j:
            continue
        x = MX + j * CW; y = MY + i * CH
        d.text((x + 12, y + 32), '%.1f' % vals[i, j], font=f_v, fill=(250, 250, 250))
out = ROOT / 'sig' / 'idlab_person_matrix.png'
im_p.save(out)
off = vals[~np.eye(n, dtype=bool)]
print('已写', out.name, 'off-diag min %.2f max %.2f  阈 %.2f' % (off.min(), off.max(), TH))
