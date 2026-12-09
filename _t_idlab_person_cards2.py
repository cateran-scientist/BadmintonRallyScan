# -*- coding: utf-8 -*-
"""每个人的「原型卡片」v2：M0 / M1 两张标准骨架 + 纯原图训练帧（2026-12-09 22:2x）

用户要求（12-09 22:1x）：
  「每个人：两张标准骨架着色图，一张 M0，一张 M1；20 张图片上面不要画框、骨架、或掩膜。」

与 v1（`_t_idlab_person_cards.py`）的区别：
  1. 骨架图两张并排：左 M0（骨架圆盘/四边形，段内**全部**像素）、右 M1（同段 ∩ 人形分割掩膜，
     只取人形内像素，段内人形像素 <15 视为该段无数据）。
  2. M0/M1 用**同一份缓存、同一个裁剪窗口**（`chroma_humanseg`：1.25× 正方形裁图），
     差别只有 mask 这一项，任何颜色变化都能归因到 mask。
  3. 训练帧不再叠任何东西 —— 纯原图贴身裁剪（12% padding），无框、无骨架、无掩膜。

每人一张 PNG：
  ① M0 标准骨架（每段填 M0 原型 a,b，L=128）
  ② M1 标准骨架（同一套几何，颜色来自 M1 原型）
  ③ 34 段数值表：每段左色块=M0、右色块=M1，数字=|Δab|（CIELAB 两分量欧氏，直观量）
  ④ 训练帧 20 张（纯原图）

★ 追踪号：humanseg 缓存 12-09 11:03 生成，早于 17:00 重编号 ⇒ meta 里 tid 是**旧号**；
  用「帧 + 人」建映射换成新号（18555 条、零冲突），与 pose_tracks / identity_labels 对齐。
只读：annot.mp4 / pose_tracks / identity_labels / chroma_humanseg 缓存。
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
PAD = 0.12
MIN_SEG = 20
MIN_IN = 15            # 与 `_t_chroma_humanseg_eval2.py` 的 M1 口径一致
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
D = NS * 2

F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_title = ImageFont.truetype(FB, 29)
f_sub = ImageFont.truetype(F, 18)
f_head = ImageFont.truetype(FB, 18)
f_leg = ImageFont.truetype(F, 14)
f_tile = ImageFont.truetype(F, 13)
f_foot = ImageFont.truetype(F, 15)

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA, MI, CN = z['meta'], z['na'], z['ni'], z['ma'], z['mi'], z['cn']
NAMES_Z = [str(x) for x in z['names']]
assert NAMES_Z == NAMES, '段名顺序必须一致'

LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
MODEL = json.load(open(ROOT / 'sig' / 'chroma_idlab_model.json', encoding='utf-8'))
SIGMA = np.array(MODEL['sigma'], np.float64)
TH = 13.96                       # §30B.6 定稿阈值（model.json 里 14.25 是旧值）
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']
FPS = float(PT['fps'])

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

# --- 帧+人 → 当前追踪号（缓存是 17:00 重编号之前算的） ---
WT = {}
for t_, segs_ in LB['assign'].items():
    for s in segs_:
        w_ = int(s['who'])
        for f_ in range(int(s['f0']), int(s['f1']) + 1):
            WT[(f_, w_)] = int(t_)


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v)
        v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


segs = []
for (t, s), ks in key.items():
    if len(ks) < MIN_SEG:
        continue
    ks = np.array(sorted(ks))
    w_ = int(who[ks[0]])
    tids = collections.Counter(WT.get((int(frame[k]), w_)) for k in ks)
    tids.pop(None, None)
    newt = tids.most_common(1)[0][0] if tids else None
    segs.append(dict(old=t, new=newt, seg=s, who=w_, f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i

by_who = {}
for sx in segs:
    by_who.setdefault(sx['who'], []).append(sx)


def build(field_v, field_n, min_px):
    FP = np.full((len(segs), D), np.nan, np.float32)
    VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        ok = (N >= min_px).repeat(2, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


def proto_of(FP, VAL):
    """每人原型 = 各段指纹逐维中位数；该维在过半段里有效才算数，否则判无数据。"""
    out = {}
    for w_, v in by_who.items():
        idx = [sx['sid'] for sx in v]
        M = FP[idx]; Vv = VAL[idx]
        mu = np.zeros(D, np.float32); okv = np.zeros(D, bool)
        for j in range(D):
            sel = Vv[:, j] & np.isfinite(M[:, j])
            if sel.sum() >= max(1, len(idx) * 0.5):
                mu[j] = np.median(M[sel, j]); okv[j] = True
        out[w_] = (mu, okv)
    return out


PR0 = proto_of(*build(MA, NA, 1))
PR1 = proto_of(*build(MI, NI, MIN_IN))


def pdist(u, v, vu, vv):
    m = vu & vv
    k = int(m.sum())
    if k < 8:
        return float('nan')
    return float(np.sqrt((((u[m] - v[m]) ** 2) / SIGMA[m] ** 2).sum() * (D / k)))


def lab2bgr(L, a, b):
    px = np.uint8([[[int(np.clip(L, 0, 255)), int(np.clip(a + 128, 0, 255)),
                     int(np.clip(b + 128, 0, 255))]]])
    return tuple(int(x) for x in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def canon(w, h):
    """标准骨架：直立固定比例，34 段掩膜的几何与生产口径相同（线宽 18% 框宽 / 脚 6% / 头 6%）。"""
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
    bw = 0.26 * w
    r = max(2, int(round(bw * 0.09)))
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
    rf = max(2, int(round(bw * 0.06)))
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        ax, ay = P[a]
        for j, (ya, yb) in enumerate(((ay - 1.3 * rf, ay), (ay, ay + 1.8 * rf))):
            xa, xb = int(round(ax - rf)), int(round(ax + rf))
            m = np.zeros((h, w), np.uint8)
            m[max(0, int(ya)):min(h, int(yb)), max(0, int(xa)):min(w, int(xb))] = 1
            out['foot%s%d' % (side, j)] = m.astype(bool)
    cx, cy = int(P[NOSE][0]), int(P[NOSE][1])
    rr = max(4, int(round(0.82 * h * 0.06)))
    m = np.zeros((h, w), np.uint8)
    cv2.circle(m, (cx, cy), rr, 1, -1)
    mb = m.astype(bool); yy = np.arange(h)[:, None]
    out['head0'] = mb & (yy < cy - rr * 0.35)
    out['head1'] = mb & (yy >= cy - rr * 0.35)
    return out, P


EDGES = [(SHO_L, SHO_R), (SHO_L, HIP_L), (SHO_R, HIP_R), (HIP_L, HIP_R),
         (SHO_L, ELB_L), (ELB_L, WRI_L), (SHO_R, ELB_R), (ELB_R, WRI_R),
         (HIP_L, KNE_L), (KNE_L, ANK_L), (HIP_R, KNE_R), (KNE_R, ANK_R)]


def draw_skel(proto, okv, w, h):
    cm, CP = canon(w, h)
    sk = np.full((h, w, 3), 22, np.uint8)
    nblank = 0
    for i, nm in enumerate(NAMES):
        a, b = proto[2 * i], proto[2 * i + 1]
        if okv[2 * i] and not (abs(a) < 1e-9 and abs(b) < 1e-9):
            sk[cm[nm]] = lab2bgr(128, a, b)
        else:
            sk[cm[nm]] = (74, 74, 74)          # 灰 = 该段无数据
            nblank += 1
    for a_, b_ in EDGES:
        cv2.line(sk, (int(CP[a_][0]), int(CP[a_][1])), (int(CP[b_][0]), int(CP[b_][1])),
                 (52, 52, 52), 1, cv2.LINE_AA)
    return sk, nblank


def mmss(fi):
    sec = fi / FPS
    m = int(sec // 60)
    return '%d:%05.2f' % (m, sec - 60 * m)


def det_at(n, w_):
    nt = WT.get((n, w_))
    if nt is None:
        return None
    for x in ROWS[n]['dets']:
        if x['id'] == nt:
            return x
    return None


def pick_frame(w_, ks, near=None, avoid=None):
    """near 是**帧号**（不是缓存索引）；avoid 里的帧号不再选（避免同一段重复出图）。"""
    avoid = set(avoid or ())
    fk = frame[ks]
    mid = int(near) if near is not None else int(np.median(fk))
    ks_use = ks
    if near is not None and len(ks) > 6:
        tol = max(3, int(0.12 * len(ks)))
        near_ks = ks[np.abs(fk - int(near)) <= tol]
        if len(near_ks):
            ks_use = near_ks
    for pool in ([k for k in ks_use if int(frame[k]) not in avoid], list(ks_use)):
        best = None
        for k in pool:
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
        if best is not None:
            return best[1], best[2]
    return None, None


# ---------------- 布局 ----------------
CANW, CANH = 1920, 1070
SW, SH = 300, 574
SX0, SX1, SY = 32, 358, 104
GX, GY, GW, GH = 32, 702, 160, 32
TX0, TY0, TW, THT = 700, 104, 228, 196
TGX, TGY, TCAP = 8, 6, 22

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
_fcache = {}


def get_frame(n):
    if n in _fcache:
        return _fcache[n]
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    if not ok:
        return None
    if len(_fcache) > 6:
        _fcache.clear()
    _fcache[n] = fr
    return fr


def render_tile(n, e):
    """纯原图：贴身裁剪 + 等比缩放，**不画框、骨架、掩膜**。"""
    bb = e['bbox']
    fr = get_frame(n)
    if fr is None:
        return None
    H, W = fr.shape[:2]
    bw = (bb[2] - bb[0]) * W; bh = (bb[3] - bb[1]) * H
    px_, py_ = PAD * bw, PAD * bh
    x0 = max(0, int(bb[0] * W - px_)); x1 = min(W, int(bb[2] * W + px_) + 1)
    y0 = max(0, int(bb[1] * H - py_)); y1 = min(H, int(bb[3] * H + py_) + 1)
    crop = fr[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    sc = min(TW / cw, THT / ch)
    pw, ph = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    img = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_CUBIC)
    tile = np.full((THT, TW, 3), 22, np.uint8)
    ox, oy = (TW - pw) // 2, (THT - ph) // 2
    tile[oy:oy + ph, ox:ox + pw] = img
    return tile


def person_card(w_):
    v = by_who[w_]
    p0, ok0 = PR0[w_]
    p1, ok1 = PR1[w_]
    nfr = sum(len(sx['ks']) for sx in v)
    others = [(pdist(p0, PR0[o][0], ok0, PR0[o][1]), o) for o in PR0 if o != w_]
    others.sort()
    near_d, near_w = others[0]

    canvas = np.full((CANH, CANW, 3), 15, np.uint8)

    sk0, nb0 = draw_skel(p0, ok0, SW, SH)
    sk1, nb1 = draw_skel(p1, ok1, SW, SH)
    canvas[SY:SY + SH, SX0:SX0 + SW] = sk0
    canvas[SY:SY + SH, SX1:SX1 + SW] = sk1
    cv2.rectangle(canvas, (SX0, SY), (SX0 + SW - 1, SY + SH - 1), (52, 52, 52), 1)
    cv2.rectangle(canvas, (SX1, SY), (SX1 + SW - 1, SY + SH - 1), (52, 52, 52), 1)

    # 每个色块画 M0 / M1 两版，Δ = |Δab|
    for i, nm in enumerate(NAMES):
        cx_ = GX + (i // 9) * GW
        cy_ = GY + (i % 9) * GH
        a0, b0 = p0[2 * i], p0[2 * i + 1]
        a1, b1 = p1[2 * i], p1[2 * i + 1]
        o0 = bool(ok0[2 * i]) and not (abs(a0) < 1e-9 and abs(b0) < 1e-9)
        o1 = bool(ok1[2 * i]) and not (abs(a1) < 1e-9 and abs(b1) < 1e-9)
        c0 = lab2bgr(128, a0, b0) if o0 else (44, 44, 44)
        c1 = lab2bgr(128, a1, b1) if o1 else (44, 44, 44)
        cv2.rectangle(canvas, (cx_, cy_ + 6), (cx_ + 13, cy_ + 24), c0, -1)
        cv2.rectangle(canvas, (cx_ + 16, cy_ + 6), (cx_ + 29, cy_ + 24), c1, -1)
        cv2.rectangle(canvas, (cx_, cy_ + 6), (cx_ + 29, cy_ + 24), (78, 78, 78), 1)

    # 训练帧分配：每段 1 张，余量轮转给最长的段
    alloc = [1] * len(v)
    rest = max(0, N_TILE - len(v))
    order = sorted(range(len(v)), key=lambda i: -len(v[i]['ks']))
    for j in range(rest):
        alloc[order[j % len(order)]] += 1

    tiles = []
    used = set()
    for si_, sx in enumerate(v):
        n_take = min(alloc[si_], max(1, len(sx['ks']) // 3))
        ks = sx['ks']
        fk = frame[ks]
        if n_take == 1:
            picks = [int(np.median(fk))]
        else:
            pos = np.linspace(0.04, 0.96, n_take)
            picks = [int(fk[int(round(p * (len(ks) - 1)))]) for p in pos]
        for p in picks:
            if len(tiles) >= N_TILE:
                break
            n, e = pick_frame(sx['who'], ks, near=p, avoid=used)
            if e is None or n in used:
                continue
            used.add(n)
            im = render_tile(n, e)
            if im is None:
                continue
            tiles.append((im, '#%s  %s–%s' % (sx['new'] if sx['new'] else sx['old'],
                                              mmss(sx['f0']), mmss(sx['f1']))))

    # 段太少 / 窗口互相重叠时可能凑不满 20 张 ⇒ 从该人所有帧里均匀补齐（仍不重复）
    if len(tiles) < N_TILE:
        allf = sorted(set(int(frame[k]) for sx in v for k in sx['ks']) - used)
        need = N_TILE - len(tiles)
        if allf:
            for p in np.linspace(0, len(allf) - 1, need).astype(int):
                n = allf[int(p)]
                e = det_at(n, v[0]['who'])
                if e is None:
                    continue
                im = render_tile(n, e)
                if im is None:
                    continue
                used.add(n)
                tiles.append((im, '#%s  %s' % (v[0]['new'] if v[0]['new'] else v[0]['old'],
                                               mmss(n))))

    for i, (im, _) in enumerate(tiles):
        r_, c_ = divmod(i, 5)
        tx = TX0 + c_ * (TW + TGX)
        ty = TY0 + r_ * (THT + TCAP + TGY)
        canvas[ty:ty + THT, tx:tx + TW] = im

    im_p = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im_p)
    name = HN[w_] if 0 <= w_ < len(HN) else '?'
    d.text((32, 12), '%s · 原型  M0 vs M1 · %d 段 / %d 帧' % (name, len(v), nfr),
           font=f_title, fill=(238, 238, 238))
    d.text((32, 50), 'M0 和 M1 用的是同一批帧、同一个裁剪窗口，唯一的区别是「采哪些像素」；'
                     '最近的人 %s  %.2f（阈值 %.2f）' % (HN[near_w], near_d, TH),
           font=f_sub, fill=(150, 195, 235) if near_d > TH else (240, 165, 115))

    d.text((SX0, 78), '① M0 骨架圆盘（段内全部像素）', font=f_head, fill=(205, 205, 205))
    d.text((SX1, 78), '② M1 硬交集（只留人形内像素）', font=f_head, fill=(205, 205, 205))
    d.text((GX, 682), '③ 每段颜色：左块 M0 / 右块 M1，数字 = 两版颜色差 |Δab|',
           font=f_head, fill=(205, 205, 205))
    d.text((TX0, 78), '④ 训练帧 %d 张：纯原图，没有框 / 骨架 / 掩膜' % len(tiles),
           font=f_head, fill=(205, 205, 205))

    for i, nm in enumerate(NAMES):
        cx_ = GX + (i // 9) * GW
        cy_ = GY + (i % 9) * GH
        a0, b0 = p0[2 * i], p0[2 * i + 1]
        a1, b1 = p1[2 * i], p1[2 * i + 1]
        o0 = bool(ok0[2 * i]) and not (abs(a0) < 1e-9 and abs(b0) < 1e-9)
        o1 = bool(ok1[2 * i]) and not (abs(a1) < 1e-9 and abs(b1) < 1e-9)
        if o0 and o1:
            txt = '%s  %.1f' % (nm, math.hypot(a1 - a0, b1 - b0))
            fc = (206, 206, 206)
        elif o0 and not o1:
            txt = '%s  缺' % nm
            fc = (240, 165, 115)
        elif o0:
            txt = '%s  灰' % nm
            fc = (120, 120, 120)
        else:
            txt = '%s  —' % nm
            fc = (96, 96, 96)
        d.text((cx_ + 34, cy_ + 6), txt, font=f_leg, fill=fc)

    for i, (im, cap_t) in enumerate(tiles):
        r_, c_ = divmod(i, 5)
        tx = TX0 + c_ * (TW + TGX)
        ty = TY0 + r_ * (THT + TCAP + TGY)
        d.text((tx + 1, ty + THT + 4), cap_t, font=f_tile, fill=(184, 184, 184))

    nv0 = int(ok0[0::2].sum()); nv1 = int(ok1[0::2].sum())
    dmiss = [NAMES[i] for i in range(NS) if ok0[2 * i] and not ok1[2 * i]]
    dabs = [math.hypot(p1[2 * i] - p0[2 * i], p1[2 * i + 1] - p0[2 * i + 1])
            for i in range(NS) if ok0[2 * i] and ok1[2 * i]]
    dmed = float(np.median(dabs)) if dabs else float('nan')
    dmax = float(np.max(dabs)) if dabs else float('nan')
    d.text((32, CANH - 56),
           'M0 有数据 %d / 34 段，M1 有数据 %d / 34 段；两版颜色差 |Δab| 中位 %.1f、最大 %.1f。'
           'M1 丢掉的段：%s' % (nv0, nv1, dmed, dmax, ('、'.join(dmiss) if dmiss else '无')),
           font=f_foot, fill=(168, 168, 168))
    d.text((32, CANH - 28),
           '灰 = 该段没数据（M1 要求段内人形像素 ≥%d 且关键点置信度 ≥%.2f，不满足就作废）'
           % (MIN_IN, MIN_CONF), font=f_foot, fill=(126, 126, 126))

    out = ROOT / 'sig' / ('idlab_p2_%s.png' % name)
    im_p.save(out)
    print('已写 %-26s %2d段 %5d帧 %2d图 | M0 %2d段 M1 %2d段 | 最近 %s %.2f'
          % (out.name, len(v), nfr, len(tiles), nv0, nv1, HN[near_w], near_d))


for w_ in sorted(by_who):
    person_card(w_)
cap.release()

# ---------- 6 人原型互距：M0 / M1 各一张 ----------
ws = sorted(PR0)
n = len(ws)
CW, CH = 118, 88
MX, MY = 190, 150
MW, MH = MX + n * CW + 40, MY + n * CH + 176

for tag, PR, fname in (('M0', PR0, 'idlab_p2_matrix_M0.png'), ('M1', PR1, 'idlab_p2_matrix_M1.png')):
    canvas = np.full((MH, MW, 3), 16, np.uint8)
    vals = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            vals[i, j] = 0.0 if i == j else pdist(PR[ws[i]][0], PR[ws[j]][0], PR[ws[i]][1], PR[ws[j]][1])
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
    f_t2 = ImageFont.truetype(FB, 26)
    f_c = ImageFont.truetype(FB, 20)
    f_v = ImageFont.truetype(F, 17)
    d.text((24, 14), '6 人原型互距 · %s（白化欧氏 68 维；越小越像）' % tag, font=f_t2, fill=(238, 238, 238))
    d.text((24, 48), '红框 = 距离 ≤ 阈值 %.2f（会被判成同一人）。阈值是严格交叉验证的等错误点。' % TH,
           font=f_foot, fill=(162, 162, 162))
    d.text((24, 72), 'M1 与 M0 用同一批帧和同一裁剪窗口，只改「采哪些像素」。郭只有 1 段，原型就是那一段本身。',
           font=f_foot, fill=(140, 140, 140))
    off = vals[~np.eye(n, dtype=bool)]
    d.text((24, MH - 46), '红框 %d 个（共 %d 对人），两两最小 %.2f / 最大 %.2f。'
           % (int((off <= TH).sum()), n * (n - 1), off.min(), off.max()),
           font=f_foot, fill=(150, 150, 150))
    for i, w_ in enumerate(ws):
        d.text((26, MY + i * CH + CH // 2 - 12), HN[w_], font=f_c, fill=(225, 225, 225))
        d.text((MX + i * CW + 8, MY - 30), HN[w_], font=f_c, fill=(225, 225, 225))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            x = MX + j * CW; y = MY + i * CH
            d.text((x + 12, y + 32), '%.1f' % vals[i, j], font=f_v, fill=(250, 250, 250))
    im_p.save(ROOT / 'sig' / fname)
    print('已写', fname, 'off-diag min %.2f max %.2f' % (off.min(), off.max()))
