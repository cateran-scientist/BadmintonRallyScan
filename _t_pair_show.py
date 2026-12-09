# -*- coding: utf-8 -*-
"""两个极端对的原图 + 骨架着色（L 原文口径 M0 + L,a,b，34 段）

口径与 `_t_chroma_lab3_eval.py` 的 `M0-lab-102` 完全一致。脚本自己算一遍距离，
不依赖别处产物：

  同人最远 = 同一个人两条段里距离最大的那一对（当前 24.70）
  异人最近 = 两个不同人、时间重叠的段里距离最小的那一对（当前 19.38）

每张图两列（段 A / 段 B）：上排 3 张纯原图（无框/无骨架/无掩膜），下面是该段自己的
34 段真实 (L,a,b) 骨架，右侧列出「谁把距离顶上去」的前 8 个段。
"""
import json
import math
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

import _t_paths as P

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_SEG = 20
MIN_CONF = 0.30
PAD = 0.12
NF = 5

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
NS = len(NAMES); D3 = NS * 3

CN2 = {'torso0': '躯干·胸1', 'torso1': '躯干·胸2', 'torso2': '躯干·腹1', 'torso3': '躯干·腹2',
       'head0': '头·上', 'head1': '头·下'}

F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_t = ImageFont.truetype(FB, 30)
f_h = ImageFont.truetype(FB, 19)
f_s = ImageFont.truetype(F, 17)
f_l = ImageFont.truetype(F, 15)
f_xs = ImageFont.truetype(F, 13)

z = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
META, NA, MA3, CN = z['meta'], z['na'], z['ma3'], z['cn']
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
HN, _ = P.load_idlab(VAR)
PT = json.load(open(P.pose_json(VAR), encoding='utf-8'))
ROWS = PT['rows']; FPS = float(PT['fps'])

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
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a in segs for b in segs if a['sid'] < b['sid'] and a['who'] == b['who']]
inter = [(a, b) for a in segs for b in segs if a['sid'] < b['sid'] and a['who'] != b['who']
         and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v); v = v[o]; w = w[o]
        cw = np.cumsum(w)
        i = int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))
        out[j] = v[i]
    return out


FP = np.full((len(segs), D3), np.nan, np.float32)
VAL = np.zeros((len(segs), D3), bool)
for sx in segs:
    ks = sx['ks']
    V = MA3[ks].reshape(len(ks), D3).astype(np.float32)
    N = NA[ks]
    Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(3, 1).astype(np.float32)
    ok = (N >= 1).repeat(3, 1) & (Wc > 0)
    FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
    VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])


def sigma_w(skip):
    s = np.zeros(D3); c = np.zeros(D3)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2; c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2))
    s2 = np.where(np.isfinite(s2), s2, mu)
    return 1.0 / (s2 + 0.1 * mu + 0.0025)


def dist(a, b):
    w = sigma_w({int(fold[a['sid']]), int(fold[b['sid']])})
    u, v = FP[a['sid']], FP[b['sid']]
    m = VAL[a['sid']] & VAL[b['sid']]
    k = int(m.sum())
    c = np.zeros(D3)
    c[m] = ((u[m] - v[m]) ** 2) * w[m] * (D3 / k)
    return math.sqrt(float(c.sum())), c, (u, v)


A = [(p, dist(*p)[0]) for p in intra]
B = [(p, dist(*p)[0]) for p in inter]
pA, dA = max(A, key=lambda t: t[1])
pB, dB = min(B, key=lambda t: t[1])
TH = 18.20   # 本轮 M0-lab-102 的 EER 阈值（重跑 eval 得到的同一个数）

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
_fc = {}


def get_frame(n):
    if n in _fc:
        return _fc[n]
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    if not ok:
        return None
    if len(_fc) > 4:
        _fc.clear()
    _fc[n] = fr
    return fr


def mmss(fi):
    s = fi / FPS
    return '%d:%05.2f' % (int(s // 60), s - 60 * int(s // 60))


def det_at(n, t_):
    for x in ROWS[n]['dets']:
        if x['id'] == t_:
            return x
    return None


def crop_of(n, t_, W=250, H=250):
    e = det_at(n, t_)
    fr = get_frame(n)
    if e is None or fr is None:
        return None
    bb = e['bbox']
    Hh, Ww = fr.shape[:2]
    bw = (bb[2] - bb[0]) * Ww; bh = (bb[3] - bb[1]) * Hh
    px, py = PAD * bw, PAD * bh
    x0 = max(0, int(bb[0] * Ww - px)); x1 = min(Ww, int(bb[2] * Ww + px) + 1)
    y0 = max(0, int(bb[1] * Hh - py)); y1 = min(Hh, int(bb[3] * Hh + py) + 1)
    c = fr[y0:y1, x0:x1]
    if c.size == 0:
        return None
    ch, cw = c.shape[:2]
    sc = min(W / cw, H / ch)
    im = cv2.resize(c, (max(1, int(cw * sc)), max(1, int(ch * sc))), interpolation=cv2.INTER_CUBIC)
    t = np.full((H, W, 3), 22, np.uint8)
    t[(H - im.shape[0]) // 2:(H - im.shape[0]) // 2 + im.shape[0],
      (W - im.shape[1]) // 2:(W - im.shape[1]) // 2 + im.shape[1]] = im
    return t


def lab2bgr(L, a, b):
    px = np.uint8([[[int(np.clip(round(L), 0, 255)), int(np.clip(round(a + 128), 0, 255)),
                     int(np.clip(round(b + 128), 0, 255))]]])
    return tuple(int(x) for x in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def canon(w, h):
    fx = lambda x: x * w
    fy = lambda y: y * h
    Pm = {NOSE: (fx(.500), fy(.118)), EYE_L: (fx(.474), fy(.104)), EYE_R: (fx(.526), fy(.104)),
          EAR_L: (fx(.450), fy(.108)), EAR_R: (fx(.550), fy(.108)),
          SHO_L: (fx(.400), fy(.235)), SHO_R: (fx(.600), fy(.235)),
          ELB_L: (fx(.340), fy(.370)), ELB_R: (fx(.660), fy(.370)),
          WRI_L: (fx(.300), fy(.505)), WRI_R: (fx(.700), fy(.505)),
          HIP_L: (fx(.443), fy(.505)), HIP_R: (fx(.557), fy(.505)),
          KNE_L: (fx(.435), fy(.720)), KNE_R: (fx(.565), fy(.720)),
          ANK_L: (fx(.430), fy(.915)), ANK_R: (fx(.570), fy(.915))}
    r = max(2, int(round(0.26 * w * 0.09)))
    out = {}
    for j in range(4):
        t0, t1 = j / 4.0, (j + 1) / 4.0
        poly = np.array([lerp(Pm[SHO_L], Pm[HIP_L], t0), lerp(Pm[SHO_R], Pm[HIP_R], t0),
                         lerp(Pm[SHO_R], Pm[HIP_R], t1), lerp(Pm[SHO_L], Pm[HIP_L], t1)], np.int32)
        m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [poly], 1)
        out['torso%d' % j] = m.astype(bool)
    for base, aL, bL, aR, bR, nb in LIMB:
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            for j in range(nb):
                p0 = lerp(Pm[a], Pm[b], j / float(nb)); p1 = lerp(Pm[a], Pm[b], (j + 1) / float(nb))
                m = np.zeros((h, w), np.uint8)
                cv2.line(m, (int(round(p0[0])), int(round(p0[1]))),
                         (int(round(p1[0])), int(round(p1[1]))), 1, thickness=2 * r)
                out['%s%s%d' % (base, side, j)] = m.astype(bool)
    rf = max(2, int(round(0.26 * w * 0.06)))
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        ax, ay = Pm[a]
        for j, (ya, yb) in enumerate(((ay - 1.3 * rf, ay), (ay, ay + 1.8 * rf))):
            m = np.zeros((h, w), np.uint8)
            m[max(0, int(ya)):min(h, int(yb)), max(0, int(ax - rf)):min(w, int(ax + rf))] = 1
            out['foot%s%d' % (side, j)] = m.astype(bool)
    cx, cy = int(Pm[NOSE][0]), int(Pm[NOSE][1])
    rr = max(4, int(round(0.82 * h * 0.06)))
    m = np.zeros((h, w), np.uint8); cv2.circle(m, (cx, cy), rr, 1, -1)
    mb = m.astype(bool); yy = np.arange(h)[:, None]
    out['head0'] = mb & (yy < cy - rr * 0.35)
    out['head1'] = mb & (yy >= cy - rr * 0.35)
    return out, Pm


EDGES = [(SHO_L, SHO_R), (SHO_L, HIP_L), (SHO_R, HIP_R), (HIP_L, HIP_R),
         (SHO_L, ELB_L), (ELB_L, WRI_L), (SHO_R, ELB_R), (ELB_R, WRI_R),
         (HIP_L, KNE_L), (KNE_L, ANK_L), (HIP_R, KNE_R), (KNE_R, ANK_R)]


def draw_skel(proto, okv, w, h):
    cm, CP = canon(w, h)
    sk = np.full((h, w, 3), 20, np.uint8)
    miss = []
    for nm in NAMES:
        i = NAMES.index(nm)
        L, a, b = proto[3 * i], proto[3 * i + 1], proto[3 * i + 2]
        if okv[3 * i]:
            sk[cm[nm]] = lab2bgr(L, a, b)
        else:
            sk[cm[nm]] = (66, 66, 66)
            miss.append(nm)
    for a_, b_ in EDGES:
        cv2.line(sk, (int(CP[a_][0]), int(CP[a_][1])), (int(CP[b_][0]), int(CP[b_][1])),
                 (50, 50, 50), 1, cv2.LINE_AA)
    return sk, miss


CANW, CANH = 1200, 1010
SKW, SKH = 306, 524
TILE = 236


def render(pair, dval, tag, note, fname):
    a, b = pair
    canvas = np.full((CANH, CANW, 3), 16, np.uint8)
    dv, contrib, _ = dist(a, b)
    per = contrib.reshape(NS, 3).sum(1)
    order = np.argsort(-per)
    TX = []
    TX.append((24, 12, '%s  %.2f（阈值 %.2f）' % (tag, dv, TH), f_t, (240, 240, 240)))
    TX.append((24, 52, note, f_s, (150, 195, 235)))

    y0 = 96
    for ci, sx in enumerate(pair):
        X = 24 + ci * 396
        name = HN[sx['who']]
        TX.append((X, y0, '段 %s  #%d · %s' % ('AB'[ci], sx['tid'], name), f_h, (232, 232, 232)))
        TX.append((X, y0 + 24, '%s–%s · %d 帧' % (mmss(sx['f0']), mmss(sx['f1']), len(sx['ks'])),
                   f_l, (168, 168, 168)))
        # 2 张纯原图（列宽只够 2 张 236）
        W2 = 188
        fk = frame[sx['ks']]
        picks = [int(fk[int(round(p * (len(fk) - 1)))]) for p in (0.10, 0.62, 0.95)] if len(fk) > 3 else [int(fk[0])]
        used = set(); px = X
        for n in picks[:2]:
            cand = sx['ks'][np.argsort(np.abs(fk - n))[:60]]
            tile = None
            for k in cand:
                nn = int(frame[k])
                if nn in used:
                    continue
                t_ = crop_of(nn, sx['tid'], W2, W2)
                if t_ is not None:
                    tile = t_; used.add(nn); nsel = nn
                    break
            if tile is None:
                continue
            canvas[y0 + 48:y0 + 48 + W2, px:px + W2] = tile
            cv2.rectangle(canvas, (px, y0 + 48), (px + W2 - 1, y0 + 48 + W2 - 1), (58, 58, 58), 1)
            px += W2 + 10
        # 骨架（该段自己的颜色）
        sk, miss = draw_skel(FP[sx['sid']], VAL[sx['sid']], SKW, SKH)
        TX.append((X, y0 + 48 + W2 + 4, '原图 2 张 · 无任何标注', f_xs, (150, 150, 150)))
        sy = y0 + 48 + W2 + 56
        canvas[sy:sy + SKH, X:X + SKW] = sk
        cv2.rectangle(canvas, (X, sy), (X + SKW - 1, sy + SKH - 1), (58, 58, 58), 1)
        TX.append((X, sy - 24, '该段自己的 34 段颜色（M0）', f_h, (205, 205, 205)))
        if miss:
            TX.append((X + 4, sy + SKH - 20, '灰 = 该段无有效像素：%s' % '、'.join(miss[:5]), f_xs, (150, 150, 150)))

    # 右栏：贡献列表
    RX = 828
    TX.append((RX, 96, '这一对的距离由这些段贡献', f_h, (222, 222, 222)))
    TX.append((RX, 122, '白化单位；平方和 = 距离²。', f_xs, (132, 132, 132)))
    TX.append((RX, 140, '两个色块 = 段 A 的颜色 / 段 B 的颜色。', f_xs, (132, 132, 132)))
    y = 176
    top = max(1.0, per[order[0]])
    for j in order[:10]:
        if per[j] < 1.0:
            break
        i0 = 3 * j
        nm = NAMES[j]
        cA = lab2bgr(FP[a['sid']][i0], FP[a['sid']][i0 + 1], FP[a['sid']][i0 + 2]) if VAL[a['sid']][i0] else (46, 46, 46)
        cB = lab2bgr(FP[b['sid']][i0], FP[b['sid']][i0 + 1], FP[b['sid']][i0 + 2]) if VAL[b['sid']][i0] else (46, 46, 46)
        cv2.rectangle(canvas, (RX, y), (RX + 26, y + 20), cA, -1)
        cv2.rectangle(canvas, (RX + 28, y), (RX + 54, y + 20), cB, -1)
        cv2.rectangle(canvas, (RX, y), (RX + 54, y + 20), (80, 80, 80), 1)
        TX.append((RX + 62, y + 1, '%-9s' % ('%s %s' % (nm, CN2.get(nm, ''))), f_l, (216, 216, 216)))
        TX.append((RX + 206, y + 1, '%6.1f' % per[j], f_l, (240, 200, 130)))
        wbar = int(min(1.0, per[j] / top) * 92)
        cv2.rectangle(canvas, (RX + 274, y + 4), (RX + 274 + wbar, y + 17), (90, 130, 180), -1)
        dlt = [FP[b['sid']][i0 + q] - FP[a['sid']][i0 + q] if VAL[a['sid']][i0 + q] else float('nan') for q in range(3)]
        TX.append((RX + 8, y + 22, 'ΔL%+6.0f  Δa%+5.0f  Δb%+5.0f' % tuple(dlt), f_xs, (152, 152, 152)))
        y += 48

    # 结论
    yy = 968
    TX.append((24, yy - 30, '距离 %.2f %s 阈值 %.2f' % (dv, '>' if dv > TH else '≤', TH), f_h,
               (240, 120, 120) if dv > TH else (120, 220, 140)))
    if tag.startswith('同人'):
        verdict = ('漏判：同一个人被判成两个人' if dv > TH
                   else '没判错，余量 %.2f' % (TH - dv))
    else:
        verdict = ('误合：两个人被判成同一个人' if dv <= TH
                   else '没判错，但余量只有 %.2f —— 全部异人对里最窄的一条' % (dv - TH))
    TX.append((300, yy - 26, verdict, f_s, (212, 212, 212)))
    TX.append((24, yy, '口径：M0（段内全部像素，不用人形掩膜）× 34 段 × (L,a,b)；σ 只在「两折都不涉及」的同人对上拟合；距离按有效维折算。',
               f_xs, (146, 146, 146)))
    TX.append((24, yy + 20, '骨架颜色 = 该段 34 个部位的真实颜色（就是喂给指纹的东西）。原图未画任何框 / 骨架 / 掩膜。',
               f_xs, (146, 146, 146)))

    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    for (x_, y_, t_, fo_, c_) in TX:
        d.text((x_, y_), t_, font=fo_, fill=c_)
    out = P.out(fname)
    img.save(out)
    print('已写 %-24s d=%.2f  %s vs %s' % (out.name, dv,
                                        '#%d %s' % (a['tid'], HN[a['who']]), '#%d %s' % (b['tid'], HN[b['who']])))
    return out


render(pA, dA, '同人最远', '同一个人、两条段之间颜色差最大 —— 这一条决定「漏判」', 'pair_intra_max.png')
render(pB, dB, '异人最近', '两个不同人、时间重叠、颜色最像 —— 这一条决定「误合」', 'pair_inter_min.png')
cap.release()
