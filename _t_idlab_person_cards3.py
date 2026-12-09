# -*- coding: utf-8 -*-
"""原型卡 v3：真实颜色（含亮度）+ 去掉头（2026-12-09 23:4x）

用户 12-09 23:0x 的四条：
  0. M0/M1 区别不大，废弃 M0 换 M1；
  1. 头应该去掉（正面反面不一样，各人之间又差不多）；
  2. 骨架颜色和原图差太远：张华黑短裤 / 白护膝 / 白鞋，骨架从上到下几乎全灰；
  3. 吴的手臂偏粉红，怀疑手臂和躯干连成一片。

三条诊断（本脚本之前跑的）：
  ★ 第 2 条的根因不是采样：`_t_seg_lab_diag.py` 显示 thighL0 L=31.5（黑短裤）、
    shinR0 L=176.5（白护膝）、footL0 L=181.0（白鞋），**L 跨 150，而 a、b 三层几乎重合**。
    v2 骨架固定 L=128 只画 (a,b) ⇒ 黑短裤和白鞋在图上必然都变成中性灰。
  ★ 第 3 条不是污染：吴的 uarmL0 (L 174.8, a +24.5, b -9.5) 与 torso0 (185.5, +25, -9)
    几乎相同 —— 那是**短袖上衣**，上臂本来就被衣服盖住；前臂 farmL0 (141, +14, +15.5)
    才是皮肤。真正的问题是左右不对称（张华 farmL0 暗绿 87.8 vs farmR0 棕 123），
    说明一侧的直线掩膜落到了衣服/背景上。
  ★ 加 L 之后 `_t_chroma_lab3_eval.py`：EER 1.26% → **0.39%**（误合 2→0）。

本卡：骨架用真实 (L,a,b) 上色，去掉 head0/head1（32 段），M0 与 M1 并排，训练帧纯原图。
数据源 `chroma_lab3_ylp640_256.npz`（12-09 23:27 生成，已是当前 30 号人标，tid 无需映射）。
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
PAD = 0.12
MIN_SEG = 20
MIN_IN = 15
N_TILE = 20

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]
FOOT = [('foot', ANK_L, ANK_R, 2)]

ALL_NAMES = ['torso%d' % j for j in range(4)]
for base, _, _, _, _, nb in LIMB:
    for side in ('L', 'R'):
        for j in range(nb):
            ALL_NAMES.append('%s%s%d' % (base, side, j))
for base, _, _, nb in FOOT:
    for side in ('L', 'R'):
        for j in range(nb):
            ALL_NAMES.append('%s%s%d' % (base, side, j))
ALL_NAMES += ['head0', 'head1']
NAMES = [n for n in ALL_NAMES if not n.startswith('head')]   # 32 段
NS = len(NAMES)
D3 = len(ALL_NAMES) * 3

F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_title = ImageFont.truetype(FB, 29)
f_sub = ImageFont.truetype(F, 18)
f_head = ImageFont.truetype(FB, 18)
f_leg = ImageFont.truetype(F, 14)
f_tile = ImageFont.truetype(F, 13)
f_foot = ImageFont.truetype(F, 15)

z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA3, MI3, CN = z['meta'], z['na'], z['ni'], z['ma3'], z['mi3'], z['cn']
ZNAMES = [str(x) for x in z['names']]
assert ZNAMES == ALL_NAMES

LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']
FPS = float(PT['fps'])

frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

segs = []
for (t, s), ks in key.items():
    if len(ks) < MIN_SEG:
        continue
    ks = np.array(sorted(ks))
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
by_who = {}
for sx in segs:
    by_who.setdefault(sx['who'], []).append(sx)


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


def build(field_v, field_n, min_px):
    FP = np.full((len(segs), D3), np.nan, np.float32)
    VAL = np.zeros((len(segs), D3), bool)
    for sx in segs:
        ks = sx['ks']
        V = field_v[ks].reshape(len(ks), D3).astype(np.float32)
        N = field_n[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
        ok = (N >= min_px).repeat(3, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


def proto_of(FP, VAL):
    out = {}
    for w_, v in by_who.items():
        idx = [sx['sid'] for sx in v]
        M = FP[idx]; Vv = VAL[idx]
        mu = np.zeros(D3, np.float32); okv = np.zeros(D3, bool)
        for j in range(D3):
            sel = Vv[:, j] & np.isfinite(M[:, j])
            if sel.sum() >= max(1, len(idx) * 0.5):
                mu[j] = np.median(M[sel, j]); okv[j] = True
        out[w_] = (mu, okv)
    return out


PR0 = proto_of(*build(MA3, NA, 1))
PR1 = proto_of(*build(MI3, NI, MIN_IN))


def lab2bgr(L, a, b):
    px = np.uint8([[[int(np.clip(round(L), 0, 255)), int(np.clip(round(a + 128), 0, 255)),
                     int(np.clip(round(b + 128), 0, 255))]]])
    return tuple(int(x) for x in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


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
    """真实 (L,a,b) 上色；头不画，只留一个虚线圈提示位置。"""
    cm, CP = canon(w, h)
    sk = np.full((h, w, 3), 22, np.uint8)
    nblank = 0
    for nm in NAMES:
        i = ALL_NAMES.index(nm)
        L, a, b = proto[3 * i], proto[3 * i + 1], proto[3 * i + 2]
        if okv[3 * i] and not (abs(a) < 1e-9 and abs(b) < 1e-9):
            sk[cm[nm]] = lab2bgr(L, a, b)
        else:
            sk[cm[nm]] = (74, 74, 74)
            nblank += 1
    for a_, b_ in EDGES:
        cv2.line(sk, (int(CP[a_][0]), int(CP[a_][1])), (int(CP[b_][0]), int(CP[b_][1])),
                 (52, 52, 52), 1, cv2.LINE_AA)
    cx, cy = int(CP[NOSE][0]), int(CP[NOSE][1])
    cv2.circle(sk, (cx, cy), max(4, int(round(0.82 * h * 0.06))), (58, 58, 58), 1, cv2.LINE_AA)
    return sk, nblank


def mmss(fi):
    sec = fi / FPS
    m = int(sec // 60)
    return '%d:%05.2f' % (m, sec - 60 * m)


def det_at(n, w_):
    t_ = {s['tid'] for s in by_who.get(w_, [])}
    for x in ROWS[n]['dets']:
        if x['id'] in t_:
            return x
    return None


CANW, CANH = 1920, 1070
SW, SH = 300, 574
SX0, SX1, SY = 32, 358, 104
GX, GY, GW, GH = 32, 702, 160, 32
TX0, TY0, TW, THT = 700, 104, 228, 196
TGX, TGY, TCAP = 8, 6, 22

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
_fc = {}


def get_frame(n):
    if n in _fc:
        return _fc[n]
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    if not ok:
        return None
    if len(_fc) > 6:
        _fc.clear()
    _fc[n] = fr
    return fr


def render_tile(n, e):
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

    canvas = np.full((CANH, CANW, 3), 15, np.uint8)
    sk0, nb0 = draw_skel(p0, ok0, SW, SH)
    sk1, nb1 = draw_skel(p1, ok1, SW, SH)
    canvas[SY:SY + SH, SX0:SX0 + SW] = sk0
    canvas[SY:SY + SH, SX1:SX1 + SW] = sk1
    cv2.rectangle(canvas, (SX0, SY), (SX0 + SW - 1, SY + SH - 1), (52, 52, 52), 1)
    cv2.rectangle(canvas, (SX1, SY), (SX1 + SW - 1, SY + SH - 1), (52, 52, 52), 1)

    dabs = []
    for i, nm in enumerate(NAMES):
        j = ALL_NAMES.index(nm)
        cx_ = GX + (i // 8) * GW
        cy_ = GY + (i % 8) * GH
        L0, a0, b0 = p0[3 * j], p0[3 * j + 1], p0[3 * j + 2]
        L1, a1, b1 = p1[3 * j], p1[3 * j + 1], p1[3 * j + 2]
        o0 = bool(ok0[3 * j]) and not (abs(a0) < 1e-9 and abs(b0) < 1e-9)
        o1 = bool(ok1[3 * j]) and not (abs(a1) < 1e-9 and abs(b1) < 1e-9)
        c0 = lab2bgr(L0, a0, b0) if o0 else (44, 44, 44)
        c1 = lab2bgr(L1, a1, b1) if o1 else (44, 44, 44)
        cv2.rectangle(canvas, (cx_, cy_ + 6), (cx_ + 13, cy_ + 24), c0, -1)
        cv2.rectangle(canvas, (cx_ + 16, cy_ + 6), (cx_ + 29, cy_ + 24), c1, -1)
        cv2.rectangle(canvas, (cx_, cy_ + 6), (cx_ + 29, cy_ + 24), (78, 78, 78), 1)
        if o0 and o1:
            dabs.append(math.sqrt((L1 - L0) ** 2 + (a1 - a0) ** 2 + (b1 - b0) ** 2))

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
        picks = ([int(np.median(fk))] if n_take == 1
                 else [int(fk[int(round(p * (len(ks) - 1)))]) for p in np.linspace(0.04, 0.96, n_take)])
        for nb in picks:
            if len(tiles) >= N_TILE:
                break
            near = ks[np.argmin(np.abs(fk - nb))]
            e = None
            for k in ks[np.argsort(np.abs(fk - nb))[:120]]:
                n = int(frame[k])
                if n in used:
                    continue
                e2 = det_at(n, w_)
                if e2 is not None and len(e2.get('kpts') or []) >= 17:
                    e, n_sel = e2, n
                    break
            if e is None:
                continue
            im = render_tile(n_sel, e)
            if im is None:
                continue
            used.add(n_sel)
            tiles.append((im, '#%d  %s–%s' % (sx['tid'], mmss(sx['f0']), mmss(sx['f1']))))

    if len(tiles) < N_TILE:
        allf = sorted(set(int(frame[k]) for sx in v for k in sx['ks']) - used)
        need = N_TILE - len(tiles)
        for p in np.linspace(0, len(allf) - 1, need).astype(int) if allf else []:
            n = allf[int(p)]
            e = det_at(n, w_)
            if e is None:
                continue
            im = render_tile(n, e)
            if im is None:
                continue
            used.add(n)
            tiles.append((im, '#%d  %s' % (v[0]['tid'], mmss(n))))

    for i, (im, _) in enumerate(tiles):
        r_, c_ = divmod(i, 5)
        tx = TX0 + c_ * (TW + TGX)
        ty = TY0 + r_ * (THT + TCAP + TGY)
        canvas[ty:ty + THT, tx:tx + TW] = im

    im_p = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im_p)
    name = HN[w_] if 0 <= w_ < len(HN) else '?'
    d.text((32, 12), '%s · 原型（真实颜色 L,a,b）· %d 段 / %d 帧' % (name, len(v), nfr),
           font=f_title, fill=(238, 238, 238))
    d.text((32, 50), '骨架已按真实亮度上色（不是固定灰），头已去掉。左 M0（骨架圆盘）/ 右 M1（人形掩膜）',
           font=f_sub, fill=(150, 195, 235))

    d.text((SX0, 78), '① M0 骨架圆盘（段内全部像素）', font=f_head, fill=(205, 205, 205))
    d.text((SX1, 78), '② M1 硬交集（只留人形内像素）', font=f_head, fill=(205, 205, 205))
    d.text((GX, 682), '③ 每段颜色：左块 M0 / 右块 M1，数字 = ΔE（L、a、b 三项合起来）',
           font=f_head, fill=(205, 205, 205))
    d.text((TX0, 78), '④ 训练帧 %d 张：纯原图，没有框 / 骨架 / 掩膜' % len(tiles),
           font=f_head, fill=(205, 205, 205))

    for i, nm in enumerate(NAMES):
        j = ALL_NAMES.index(nm)
        cx_ = GX + (i // 8) * GW
        cy_ = GY + (i % 8) * GH
        o0 = bool(ok0[3 * j]) and not (abs(p0[3 * j + 1]) < 1e-9 and abs(p0[3 * j + 2]) < 1e-9)
        o1 = bool(ok1[3 * j]) and not (abs(p1[3 * j + 1]) < 1e-9 and abs(p1[3 * j + 2]) < 1e-9)
        if o0 and o1:
            de = math.sqrt(sum((p1[3 * j + q] - p0[3 * j + q]) ** 2 for q in range(3)))
            txt = '%s  %.1f' % (nm, de)
            fc = (206, 206, 206)
        elif o0:
            txt = '%s  缺' % nm
            fc = (240, 165, 115)
        else:
            txt = '%s  —' % nm
            fc = (96, 96, 96)
        d.text((cx_ + 34, cy_ + 6), txt, font=f_leg, fill=fc)

    for i, (im, cap_t) in enumerate(tiles):
        r_, c_ = divmod(i, 5)
        tx = TX0 + c_ * (TW + TGX)
        ty = TY0 + r_ * (THT + TCAP + TGY)
        d.text((tx + 1, ty + THT + 4), cap_t, font=f_tile, fill=(184, 184, 184))

    nv0 = int(sum(1 for i in NAMES if ok0[3 * ALL_NAMES.index(i)]))
    nv1 = int(sum(1 for i in NAMES if ok1[3 * ALL_NAMES.index(i)]))
    d.text((32, CANH - 56),
           'M0 有效 %d / 32 段，M1 有效 %d / 32 段；两版 ΔE 中位 %.1f、最大 %.1f。'
           % (nv0, nv1, float(np.median(dabs)) if dabs else float('nan'),
              float(np.max(dabs)) if dabs else float('nan')),
           font=f_foot, fill=(168, 168, 168))
    d.text((32, CANH - 28),
           '黑短裤 / 白护膝 / 白鞋的差别主要在亮度 L；旧版固定 L=128 只画 a、b，所以全变成灰。',
           font=f_foot, fill=(126, 126, 126))

    out = ROOT / 'sig' / ('idlab_p3_%s.png' % name)
    im_p.save(out)
    print('已写 %-26s %2d段 %5d帧 %2d图 | ΔE中位 %.1f 最大 %.1f'
          % (out.name, len(v), nfr, len(tiles),
             float(np.median(dabs)) if dabs else float('nan'),
             float(np.max(dabs)) if dabs else float('nan')))


for w_ in sorted(by_who):
    person_card(w_)
cap.release()
