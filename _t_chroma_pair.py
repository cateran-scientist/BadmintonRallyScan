# -*- coding: utf-8 -*-
"""把「同一人最大角」和「不同人最小角」这两对拿出来看：
  · 各出 4 张原始裁图（带掩膜轮廓，标出每段取色区域）
  · 各出一张「无姿势标准骨架」色度向量图（左=实测颜色含明度，右=仅色度、明度固定）
  · 逐段差异表：哪几段把这两对拉开/拉近

只读。依赖 sig/chroma_agg_<变体>.npz（由 _t_chroma_agg.py 生成）。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = sys.argv[1] if len(sys.argv) > 1 else 'ylp640_256'
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
FAR_M = 2.0
GAP_MAX = 30
N_TILE = 4                      # 每份出几张原始裁图

z = np.load(ROOT / 'sig' / ('chroma_agg_%s.npz' % VAR), allow_pickle=True)
META, VEC, WGT = z['meta'], z['vec'], z['wgt']
fidx = META[:, 0].astype(int)
ids = META[:, 1].astype(int)
gx, gy = META[:, 2], META[:, 3]

TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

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


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# ---------------- 连续轨迹段（与 _t_chroma_agg.py 完全同口径） ----------------
order = np.lexsort((fidx, ids))
seg_of = np.zeros(len(ids), np.int32)
segs = []
cur = -1; prev_id = None; prev_f = None
for k in order:
    i = int(ids[k]); f = int(fidx[k])
    if i != prev_id or prev_f is None or f - prev_f > GAP_MAX:
        cur += 1
        segs.append([cur, i, f, f, 1])
    else:
        segs[cur][3] = f
        segs[cur][4] += 1
    seg_of[k] = cur
    prev_id = i; prev_f = f


def wmedian(vals, wts):
    n, d = vals.shape
    out = np.zeros(d, np.float32)
    for j in range(d):
        o = np.argsort(vals[:, j])
        cw = np.cumsum(wts[o])
        if cw[-1] <= 0:
            continue
        k = int(np.searchsorted(cw, cw[-1] / 2.0))
        out[j] = vals[o[min(k, n - 1)], j]
    return out


def fp_of(ks, weighted, raw=False):
    V = VEC[ks]; W = WGT[ks]
    fp = np.zeros(NS * 2, np.float32)
    for j in range(NS):
        wj = W[:, j] if weighted else (W[:, j] > 0).astype(np.float32)
        if wj.sum() <= 0:
            continue
        fp[j * 2:j * 2 + 2] = wmedian(V[:, j * 2:j * 2 + 2], wj)
    nn = float(np.linalg.norm(fp))
    if nn <= 1e-6:
        return None
    # ★ 画图必须用原始 (a,b)：归一化后的分量只有 0.01~0.2 量级，色度被压扁成一片灰
    return fp if raw else fp / nn


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


# ---------------- 找出那两对（等权中值，与报告里 36.9° / 38.9° 同口径） ----------------
WEIGHTED = False
halves = []
for s in segs:
    sid, tid, f0, f1, n = s
    ks = np.where(seg_of == sid)[0]
    if len(ks) < 20:
        continue
    mid = len(ks) // 2
    a = fp_of(ks[:mid], WEIGHTED); b = fp_of(ks[mid:], WEIGHTED)
    if a is None or b is None:
        continue
    halves.append((ang(a, b), sid, tid, ks[:mid], ks[mid:], a, b))
halves.sort(key=lambda x: -x[0])
A_TOP = halves[0]
print('同一人最大角 %.1f°  → 追踪号 #%d（段 %d）' % (A_TOP[0], A_TOP[2], A_TOP[1]))

FP = {}
for s in segs:
    ks = np.where(seg_of == s[0])[0]
    if len(ks) < 3:
        continue
    f = fp_of(ks, WEIGHTED)
    if f is not None:
        FP[s[0]] = f

frame_g = {}
for k in range(len(ids)):
    frame_g.setdefault(int(fidx[k]), []).append((int(ids[k]), (gx[k], gy[k]), int(seg_of[k])))
pairs = set()
for f, lst in frame_g.items():
    for a in range(len(lst)):
        for b in range(a + 1, len(lst)):
            ia, ib = lst[a][0], lst[b][0]
            if ia == ib:
                continue
            d = math.hypot(lst[a][1][0] - lst[b][1][0], lst[a][1][1] - lst[b][1][1])
            if d > FAR_M:
                pairs.add((min(ia, ib), max(ia, ib)))
pairs = sorted(pairs)

cand = []
for (ia, ib) in pairs:
    sa = [s[0] for s in segs if s[1] == ia and s[0] in FP]
    sb = [s[0] for s in segs if s[1] == ib and s[0] in FP]
    for x in sa:
        for y in sb:
            cand.append((ang(FP[x], FP[y]), ia, ib, x, y))
cand.sort()
B_TOP = cand[0]
print('不同人最小角 %.1f°  → #%d / #%d（段 %d / %d）'
      % (B_TOP[0], B_TOP[1], B_TOP[2], B_TOP[3], B_TOP[4]))

# ---------------- 四份样本的帧下标 ----------------
def raw_of(ks):
    f = fp_of(ks, WEIGHTED, raw=True)
    return f if f is not None else np.zeros(NS * 2, np.float32)


ITEMS = [
    ('same_A', 'SAME-PERSON first half', A_TOP[2], A_TOP[3], A_TOP[5], raw_of(A_TOP[3])),
    ('same_B', 'SAME-PERSON second half', A_TOP[2], A_TOP[4], A_TOP[6], raw_of(A_TOP[4])),
    ('diff_X', 'DIFFERENT person X', B_TOP[1], np.where(seg_of == B_TOP[3])[0],
     FP[B_TOP[3]], raw_of(np.where(seg_of == B_TOP[3])[0])),
    ('diff_Y', 'DIFFERENT person Y', B_TOP[2], np.where(seg_of == B_TOP[4])[0],
     FP[B_TOP[4]], raw_of(np.where(seg_of == B_TOP[4])[0])),
]
need = {}
for tag, label, tid, ks, fp, rawv in ITEMS:
    step = max(1, len(ks) // N_TILE)
    pick = [int(ks[min(len(ks) - 1, j * step)]) for j in range(N_TILE)]
    need[tag] = pick
allf = sorted({int(fidx[k]) for ks in need.values() for k in ks})
print('需要解码帧 %d 张（最大帧号 %d）' % (len(allf), max(allf)))

# ---------------- 掩膜（与 _t_chroma_agg.py 同口径） ----------------
def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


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


# ---------------- 顺序解码，收集需要的帧 ----------------
want = set(allf)
FRAMES = {}
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    if n in want:
        FRAMES[n] = fr
    n += 1
    if n > max(allf):
        break
cap.release()
print('解码完成，取到 %d 帧' % len(FRAMES))

# ---------------- 出图：原始裁图（带掩膜轮廓） ----------------
OUT = ROOT / '.screenshots'
OUT.mkdir(exist_ok=True)
TILE_H = 420


def lab2bgr(L, a, b):
    px = np.array([[[L, a + 128.0, b + 128.0]]], np.uint8)
    return tuple(int(v) for v in cv2.cvtColor(px, cv2.COLOR_LAB2BGR)[0, 0])


tiles = {}
L_OF = {}                     # tag -> 每段实测明度中位
for tag, label, tid, ks, fp, rawv in ITEMS:
    tlist = []
    Ls = []
    for k in need[tag]:
        f = int(fidx[k])
        fr = FRAMES.get(f)
        if fr is None:
            continue
        t = ROWS[f]['t']
        e = None
        for d in ROWS[f]['dets']:
            if d['id'] == tid:
                e = d
                break
        if e is None:
            continue
        bb = e['bbox']
        H, W = fr.shape[:2]
        # ★ 边距按框自身尺寸的比例（原来写成整幅画面的 6%，裁图会比人大 3 倍，
        #   前景的人占满画面，看不出掩膜到底落在谁身上）
        pw = (bb[2] - bb[0]) * 0.35
        ph = (bb[3] - bb[1]) * 0.12
        x0 = max(0, int((bb[0] - pw) * W)); x1 = min(W, int((bb[2] + pw) * W) + 1)
        y0 = max(0, int((bb[1] - ph) * H)); y1 = min(H, int((bb[3] + ph) * H) + 1)
        crop = fr[y0:y1, x0:x1].copy()
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        mf = seg_masks(e, x0, y0, x1 - x0, y1 - y0)
        if mf:
            Lrow = np.full(NS, np.nan, np.float32)
            tint = crop.copy()
            for j, nm in enumerate(NAMES):
                m = mf.get(nm)
                if m is None or m.sum() < 8:
                    continue
                Lrow[j] = float(lab[m][:, 0].mean())
                ab = lab[m][:, 1:3].astype(np.float32).mean(axis=0)
                col = lab2bgr(float(lab[m][:, 0].mean()), float(ab[0]) - 128.0, float(ab[1]) - 128.0)
                tint[m] = col
                cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(crop, cnts, -1, (0, 0, 0), 1)
            # 取色区域按「取到的颜色」半透明涂上：涂色与底图不一致 = 该段被背景/别人污染
            crop = cv2.addWeighted(tint, 0.5, crop, 0.5, 0)
            Ls.append(Lrow)
        s = TILE_H / crop.shape[0]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), TILE_H))
        cv2.putText(crop, '#%d %s' % (tid, fmt(t)), (4, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tlist.append(crop)
    tiles[tag] = tlist
    if Ls:
        L_OF[tag] = np.nanmedian(np.stack(Ls), axis=0)
    else:
        L_OF[tag] = np.full(NS, 128.0, np.float32)
    strip = np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 6, cv2.BORDER_CONSTANT, value=(0, 0, 0))
                       for t in tlist])
    cv2.imwrite(str(OUT / ('pair_%s_%s.png' % (VAR, tag))), strip)
    print('已写 pair_%s_%s.png（%d 张裁图）' % (VAR, tag, len(tlist)))


# ---------------- 无姿势标准骨架 ----------------
SW, SH = 380, 760
SK = {                       # 固定站姿关键点（像素）
    NOSE: (190, 62), EYE_L: (176, 52), EYE_R: (204, 52), EAR_L: (164, 58), EAR_R: (216, 58),
    SHO_L: (150, 138), SHO_R: (230, 138),
    ELB_L: (120, 258), ELB_R: (260, 258),
    WRI_L: (100, 372), WRI_R: (280, 372),
    HIP_L: (164, 352), HIP_R: (216, 352),
    KNE_L: (158, 508), KNE_R: (222, 508),
    ANK_L: (152, 664), ANK_R: (228, 664),
}
TH = 30


def std_skel(fp, Lvec, title, Lfix=None):
    img = np.full((SH, SW, 3), 245, np.uint8)
    r = max(3, int(TH * 0.5))
    for j, nm in enumerate(NAMES):
        a = float(fp[j * 2]); b = float(fp[j * 2 + 1])
        L = Lfix if Lfix is not None else float(Lvec[j])
        col = lab2bgr(L, a, b)
        if nm.startswith('torso'):
            j2 = int(nm[-1])
            t0, t1 = j2 / 4.0, (j2 + 1) / 4.0
            poly = np.array([lerp(SK[SHO_L], SK[HIP_L], t0), lerp(SK[SHO_R], SK[HIP_R], t0),
                             lerp(SK[SHO_R], SK[HIP_R], t1), lerp(SK[SHO_L], SK[HIP_L], t1)],
                            np.int32)
            cv2.fillPoly(img, [poly], col)
            cv2.polylines(img, [poly], True, (90, 90, 90), 1)
        elif nm.startswith('head'):
            cx, cy = SK[NOSE]
            rr = 34
            if nm == 'head0':
                cv2.ellipse(img, (cx, cy), (rr, rr), 0, 180, 360, col, -1)
                cv2.ellipse(img, (cx, cy), (rr, rr), 0, 180, 360, (90, 90, 90), 1)
            else:
                cv2.ellipse(img, (cx, cy), (rr, rr), 0, 0, 180, col, -1)
                cv2.ellipse(img, (cx, cy), (rr, rr), 0, 0, 180, (90, 90, 90), 1)
        elif nm.startswith('foot'):
            side = nm[4]; j2 = int(nm[-1])
            a_i = ANK_L if side == 'L' else ANK_R
            ax, ay = SK[a_i]
            if j2 == 0:
                cv2.rectangle(img, (int(ax - 18), int(ay - 26)), (int(ax + 18), int(ay)), col, -1)
                cv2.rectangle(img, (int(ax - 18), int(ay - 26)), (int(ax + 18), int(ay)), (90, 90, 90), 1)
            else:
                cv2.rectangle(img, (int(ax - 18), int(ay)), (int(ax + 26), int(ay + 30)), col, -1)
                cv2.rectangle(img, (int(ax - 18), int(ay)), (int(ax + 26), int(ay + 30)), (90, 90, 90), 1)
        else:
            base = nm[:-2]; side = nm[-2]; j2 = int(nm[-1])
            n3 = 3
            if base == 'uarm':
                p0, p1 = (SK[SHO_L], SK[ELB_L]) if side == 'L' else (SK[SHO_R], SK[ELB_R])
            elif base == 'farm':
                p0, p1 = (SK[ELB_L], SK[WRI_L]) if side == 'L' else (SK[ELB_R], SK[WRI_R])
            elif base == 'thigh':
                p0, p1 = (SK[HIP_L], SK[KNE_L]) if side == 'L' else (SK[HIP_R], SK[KNE_R])
            else:
                p0, p1 = (SK[KNE_L], SK[ANK_L]) if side == 'L' else (SK[KNE_R], SK[ANK_R])
            q0 = lerp(p0, p1, j2 / float(n3))
            q1 = lerp(p0, p1, (j2 + 1) / float(n3))
            cv2.line(img, (int(q0[0]), int(q0[1])), (int(q1[0]), int(q1[1])), col, TH)
            cv2.line(img, (int(q0[0]), int(q0[1])), (int(q1[0]), int(q1[1])), (90, 90, 90), 1)
    cv2.putText(img, title, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1)
    return img


for tag, label, tid, ks, fp, rawv in ITEMS:
    a = std_skel(rawv, L_OF[tag], '%s  #%d  real' % (label, tid))
    b = std_skel(rawv, L_OF[tag], 'chroma only (L=185)', Lfix=185.0)
    cv2.imwrite(str(OUT / ('skel_%s_%s.png' % (VAR, tag))), np.hstack([a, b]))
    print('已写 skel_%s_%s.png' % (VAR, tag))


# ---------------- 逐段差异表 ----------------
def diff_table(nm, fa, fb, La, Lb):
    print('\n=== %s  夹角 %.1f° ===' % (nm, ang(fa, fb)))
    rows = []
    for j in range(NS):
        va = fa[j * 2:j * 2 + 2]; vb = fb[j * 2:j * 2 + 2]
        d = float(np.linalg.norm(va - vb))
        rows.append((d, NAMES[j], float(va[0]), float(va[1]), float(vb[0]), float(vb[1]),
                     float(La[j]), float(Lb[j])))
    rows.sort(key=lambda x: -x[0])
    print('%-10s %8s | %-18s | %-18s | %6s %6s'
          % ('段', '差异', 'A (a,b)', 'B (a,b)', 'LA', 'LB'))
    for (d, nm2, a1, b1, a2, b2, l1, l2) in rows[:10]:
        print('%-10s %8.3f | (%6.1f,%6.1f)     | (%6.1f,%6.1f)     | %6.1f %6.1f'
              % (nm2, d, a1, b1, a2, b2, l1, l2))
    tot = float(np.linalg.norm(fa - fb))
    print('  向量差范数 %.4f（越大越不像）；前 3 段贡献 %.1f%%'
          % (tot, 100.0 * sum(r[0] for r in rows[:3]) / max(1e-9, sum(r[0] for r in rows))))


diff_table('同一人 前半 vs 后半', A_TOP[5], A_TOP[6], L_OF['same_A'], L_OF['same_B'])
diff_table('不同人 X vs Y', FP[B_TOP[3]], FP[B_TOP[4]], L_OF['diff_X'], L_OF['diff_Y'])

# ---------------- 时间跨度 ----------------
print('\n=== 四份样本的时间范围 ===')
for tag, label, tid, ks, fp, rawv in ITEMS:
    fs = [int(fidx[k]) for k in ks]
    print('%-8s #%-3d %s  %d 帧  %s – %s'
          % (tag, tid, label, len(ks), fmt(ROWS[fs[0]]['t']), fmt(ROWS[fs[-1]]['t'])))
