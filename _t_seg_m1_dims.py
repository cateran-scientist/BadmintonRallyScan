# -*- coding: utf-8 -*-
"""M1 改在哪：左图 34 段逐段差值（郭 vs 梁），右图 9 个点名对的距离与阈值

只读，输出 sig/m1_dims.png
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
MIN_SEG = 20; MIN_IN = 15; NF = 5

z = np.load(ROOT / 'sig' / ('chroma_humanseg_%s.npz' % VAR), allow_pickle=True)
META = z['meta']; NA = z['na']; NI = z['ni']; MA = z['ma']; MI = z['mi']; CN = z['cn']
NAMES = [str(x) for x in z['names']]; NS = len(NAMES); D = NS * 2
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)

key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)
segs = []
for (t, s), ks in key.items():
    ks = np.array(sorted(ks))
    if len(ks) < MIN_SEG:
        continue
    segs.append(dict(tid=t, seg=s, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
segs.sort(key=lambda x: (x['who'], x['f0']))
for i, sx in enumerate(segs):
    sx['sid'] = i
fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]


def wmed(V, W, ok):
    out = np.full(V.shape[1], np.nan, np.float32)
    for j in range(V.shape[1]):
        s = ok[:, j] & (W[:, j] > 0)
        if not s.any():
            continue
        v = V[s, j]; w = W[s, j]
        o = np.argsort(v); v = v[o]; w = w[o]
        cw = np.cumsum(w)
        out[j] = v[int(min(len(v) - 1, (cw < cw[-1] / 2.0).sum()))]
    return out


def build(fv, fn, min_px):
    FP = np.full((len(segs), D), np.nan, np.float32); VAL = np.zeros((len(segs), D), bool)
    for sx in segs:
        ks = sx['ks']
        V = fv[ks].reshape(len(ks), D).astype(np.float32); N = fn[ks]
        Wc = np.where(CN[ks] > 0, CN[ks], 0).repeat(2, 1).astype(np.float32)
        ok = (N >= min_px).repeat(2, 1) & (Wc > 0)
        FP[sx['sid']] = wmed(np.where(ok, V, 0.0), Wc, ok)
        VAL[sx['sid']] = ok.any(0) & np.isfinite(FP[sx['sid']])
    return FP, VAL


FP0, V0 = build(MA, NA, 1)
FP1, V1 = build(MI, NI, MIN_IN)


def sigma_w(FP, VAL, skip):
    s = np.zeros(D); c = np.zeros(D)
    for (a, b) in intra:
        if fold[a['sid']] in skip or fold[b['sid']] in skip:
            continue
        m = VAL[a['sid']] & VAL[b['sid']]
        d = FP[a['sid']] - FP[b['sid']]
        s[m] += d[m] ** 2; c[m] += 1
    s2 = np.where(c > 0, s / np.maximum(1, c), np.nan)
    mu = float(np.nanmean(s2)) if np.isfinite(s2).any() else 1.0
    return 1.0 / (np.where(np.isfinite(s2), s2, mu) + 0.1 * mu + 0.0025)


def pair_d(a, b, FP, VAL):
    kk = tuple(sorted({int(fold[a['sid']]), int(fold[b['sid']])}))
    w = sigma_w(FP, VAL, set(kk))
    m = VAL[a['sid']] & VAL[b['sid']] & np.isfinite(FP[a['sid']]) & np.isfinite(FP[b['sid']])
    k = int(m.sum())
    if k < 8:
        return np.nan
    return float(np.sqrt((((FP[a['sid']][m] - FP[b['sid']][m]) ** 2) * w[m]).sum() * (D / k)))


def find(t, f0):
    c = [s for s in segs if s['tid'] == t and s['f0'] == f0]
    if not c:
        c = [s for s in segs if s['tid'] == t and s['f0'] <= f0 <= s['f1']]
    return c[0] if c else None


TH0, TH1 = 14.06, 16.77
FONT = 'C:/Windows/Fonts/msyh.ttc'
f_b = ImageFont.truetype(FONT, 18)
f_s = ImageFont.truetype(FONT, 15)
f_t = ImageFont.truetype(FONT, 20)

W, H = 1460, 900
im = Image.new('RGB', (W, H), (24, 24, 24))
dr = ImageDraw.Draw(im)

# ================= 左图：34 段逐段差值（郭 vs 梁 0-311） =================
a = find(1, 0); b = find(3, 0)
vals = []
for i, nm in enumerate(NAMES):
    u0 = FP0[a['sid']][2 * i:2 * i + 2]; v0 = FP0[b['sid']][2 * i:2 * i + 2]
    u1 = FP1[a['sid']][2 * i:2 * i + 2]; v1 = FP1[b['sid']][2 * i:2 * i + 2]
    d0 = float(np.hypot(*(u0 - v0))) if np.isfinite(u0).all() and np.isfinite(v0).all() else np.nan
    d1 = float(np.hypot(*(u1 - v1))) if np.isfinite(u1).all() and np.isfinite(v1).all() else np.nan
    vals.append((nm, d0, d1))

LX0, LY0, LW, LH = 92, 108, 610, 570
dr.text((LX0, 36), '郭 #1  vs  梁 #3（两个不同的人，应当拉开）', font=f_t, fill=(215, 215, 215))
dr.text((LX0, 66), '纵轴 = 每段 |Δ(a,b)| 的色度差；灰柱 = M0，蓝柱 = M1', font=f_s, fill=(160, 160, 160))
ymax = 16.0
sx = LW / NS
for gv in range(0, 17, 4):
    y = LY0 + LH - gv / ymax * LH
    dr.line([LX0, y, LX0 + LW, y], fill=(52, 52, 52))
    dr.text((LX0 - 30, y - 8), str(gv), font=f_s, fill=(140, 140, 140))
for i, (nm, d0, d1) in enumerate(vals):
    x = LX0 + i * sx
    for val, col, off in ((d0, (120, 120, 120), 0.0), (d1, (90, 160, 245), 0.55)):
        if not np.isfinite(val):
            continue
        h = min(LH, val / ymax * LH)
        x0 = x + 2 + off * (sx - 6) * 0.5
        dr.rectangle([x0, LY0 + LH - h, x0 + (sx - 6) * 0.42, LY0 + LH], fill=col)
    if i % 2 == 0:
        dr.text((x + 1, LY0 + LH + 4), nm[:5], font=ImageFont.truetype(FONT, 11), fill=(130, 130, 130))
# 标 farmR2
i_f = NAMES.index('farmR2')
x = LX0 + i_f * sx
dr.line([x + sx / 2, LY0 + LH - 0.1, x + sx / 2, LY0 + LH + 40], fill=(230, 120, 120))
dr.text((x - 34, LY0 + LH + 44), 'farmR2', font=f_s, fill=(235, 150, 150))
dr.text((x - 40, LY0 + LH + 62), '14.98→9.14', font=f_s, fill=(235, 150, 150))
dr.text((LX0, LY0 + LH + 86), '躯干（torso0~3）与大腿几乎不动：圆盘本来就在人体内，M1 没东西可切。',
        font=f_s, fill=(150, 150, 150))
dr.text((LX0, LY0 + LH + 108), '真正被切掉的是前臂（20~30 px 宽）：切走的是袖口，而袖口正是这两人唯一的区别。',
        font=f_s, fill=(150, 150, 150))

# ================= 右图：9 个点名对的距离 =================
RX0, RY0, RW, RH = 860, 116, 520, 566
dr.text((RX0 - 60, 36), '9 个点名对：M0 灰点 / M1 蓝点', font=f_t, fill=(215, 215, 215))
dr.text((RX0 - 60, 66), '两条竖虚线 = 各口径的判定阈值（左边判同一人）', font=f_s, fill=(160, 160, 160))
PICK = [('郭 vs 梁 [0-311]', 1, 0, 3, 0, 0),
        ('郭 vs 梁 [352-376]', 1, 0, 3, 352, 0),
        ('张华 #2[0-75] #2[86-267]', 2, 0, 2, 86, 1),
        ('张华 #2[0-75] #6[345-380]', 2, 0, 6, 345, 1),
        ('张华 #2[0-75] #32[5080-99]', 2, 0, 32, 5080, 1),
        ('张华 #2[86-267] #31', 2, 86, 31, 3271, 1),
        ('张华 #2[86-267] #32[4345]', 2, 86, 32, 4345, 1),
        ('张华 #31 #32[5080-99]', 31, 3271, 32, 5080, 1),
        ('张华 #32[4345] #32[5080]', 32, 4345, 32, 5080, 1)]
rows = []
for lab, ta, fa, tb, fb, same in PICK:
    A = find(ta, fa); B = find(tb, fb)
    if A is None or B is None:
        continue
    rows.append((lab, same, pair_d(A, B, FP0, V0), pair_d(A, B, FP1, V1)))
xmax = 23.0
def X(v):
    return RX0 + 40 + (v / xmax) * (RW - 60)
for gv in range(6, 24, 4):
    dr.line([X(gv), RY0, X(gv), RY0 + RH], fill=(50, 50, 50))
    dr.text((X(gv) - 8, RY0 + RH + 6), str(gv), font=f_s, fill=(140, 140, 140))
for th, col, nm, yo in ((TH0, (150, 150, 150), 'M0 阈 14.06', -18),
                        (TH1, (90, 160, 245), 'M1 阈 16.77', -34)):
    for yy in range(RY0, RY0 + RH, 10):
        dr.line([X(th), yy, X(th), yy + 5], fill=col)
    dr.text((X(th) - 30, RY0 + yo), nm, font=ImageFont.truetype(FONT, 12), fill=col)
step = RH / max(1, len(rows))
for i, (lab, same, d0, d1) in enumerate(rows):
    y = RY0 + step * (i + 0.5)
    dr.text((RX0 - 60, y - 9), lab, font=ImageFont.truetype(FONT, 12),
            fill=(190, 190, 190) if same else (235, 170, 120))
    if i:
        dr.line([RX0 - 62, y - step / 2, RX0 + RW, y - step / 2], fill=(40, 40, 40))
    if np.isfinite(d0) and np.isfinite(d1):
        dr.line([X(d0), y, X(d1), y], fill=(80, 80, 80), width=1)
    if np.isfinite(d0):
        dr.ellipse([X(d0) - 4, y - 4, X(d0) + 4, y + 4], fill=(160, 160, 160))
    if np.isfinite(d1):
        dr.ellipse([X(d1) - 4, y - 4, X(d1) + 4, y + 4], fill=(90, 160, 245))
dr.text((RX0 - 62, RY0 + RH + 42), '橙字 = 不同的人（点在阈值左边就是误合）', font=f_s, fill=(235, 170, 120))
dr.text((RX0 - 62, RY0 + RH + 64), '灰字 = 同一人（张华）：4 对靠阈值抬高「变对」，距离几乎没变',
        font=f_s, fill=(150, 150, 150))
dr.text((RX0 - 62, RY0 + RH + 86), '所以 M1 没有给张华新信息，只是把分数线放松了 19%', font=f_s, fill=(200, 200, 200))
im.save(str(ROOT / 'sig' / 'm1_dims.png'))
print('已写 sig/m1_dims.png')
for lab, same, d0, d1 in rows:
    print('%-30s %s  %.2f → %.2f' % (lab, '同人' if same else '异人', d0, d1))
