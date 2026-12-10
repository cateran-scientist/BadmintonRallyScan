# -*- coding: utf-8 -*-
"""色度掩膜改进 A/B 第 2 轮（只读实验，不动生产代码）。

第 1 轮（_t_chroma_mask2.py）结论：单纯「收窄线宽」「剔除背景像素后取中位」
      都能把异人最小角推高（33.1°→37.6°），但同人角涨得更多（最大 40.5°→56.2°），
      重叠反而变大（4.5%→9.1%）。⇒ 污染的主因不是「边缘吃进背景」，而是
      「整段落在背景上」（掩膜位置错），剔除像素救不回来，只会减少样本、放大方差。

本轮把「怎么用掩膜质量」拆成几种策略，一次遍历视频把逐帧逐段的
  均值色度 / 去背景中位色度 / 关键点置信度 / 框宽 / 核心与背景色差 / 去背景有效像素数
全部缓存下来，再离线比较 6 种加权策略，不再重跑视频。

策略：
  S0 现行           值=均值，权重=关键点置信度
  S1 +框宽门        框宽 < 60 px（远端）权重 ×0.3
  S2 +背景段门      核心与背景色差 < 10 的段整段权重 0
  S3 +框宽门+背景段门
  S4 去背景中位+背景段门+有效像素≥20
  S5 去背景中位+框宽门+背景段门+有效像素≥20
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = sys.argv[1] if len(sys.argv) > 1 else 'ylp640_256'
LIMIT_FRAMES = int(sys.argv[2]) if len(sys.argv) > 2 else 5100
STEP = 5
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
FAR_M = 2.0
GAP_MAX = 30
BG_THR = 10.0
NEFF_MIN = 8
NEFF_FULL = 20
BW_FAR = 60.0
BW_FAR_W = 0.3
CACHE = ROOT / 'sig' / ('chroma_mask3_%s.npz' % VAR)

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_R, ANK_L, ANK_R, 3)]

NAMES = ['torso%d' % j for j in range(4)]
for base, _, _, _, _, n in LIMB:
    for side in ('L', 'R'):
        for j in range(n):
            NAMES.append('%s%s%d' % (base, side, j))
for side in ('L', 'R'):
    for j in range(2):
        NAMES.append('foot%s%d' % (side, j))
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


st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
KEY = [k for k in st if 'annot.mp4' in k][0]


def _len(l):
    return math.hypot(l['p2'][0] - l['p1'][0], l['p2'][1] - l['p1'][1])


LN = {}
for l in st[KEY]['court']['lines']:
    if l['type'] not in LN or _len(l) > _len(LN[l['type']]):
        LN[l['type']] = l


def leq(l):
    x1, y1 = l['p1']; x2, y2 = l['p2']
    return (y2 - y1, x1 - x2, x2 * y1 - x1 * y2)


def inter(a, b):
    a1, b1, c1 = leq(a); a2, b2, c2 = leq(b)
    det = a1 * b2 - a2 * b1
    return ((b1 * c2 - b2 * c1) / det, (c1 * a2 - c2 * a1) / det)


def homography(src, dst):
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -x * u, -y * v]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -x * v, -y * v]); b.append(v)
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])


CW, CL = 6.10, 13.40
nBL, nBR = inter(LN['near'], LN['left']), inter(LN['near'], LN['right'])
fBL, fBR = inter(LN['far'], LN['left']), inter(LN['far'], LN['right'])
Hg_inv = np.linalg.inv(homography([[0, 0], [CW, 0], [CW, CL], [0, CL]],
                                  [nBL, nBR, fBR, fBL]))


def ground(nx, ny):
    v = Hg_inv @ np.array([nx, ny, 1.0])
    if abs(v[2]) < 1e-12:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def ell(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))


def seg_masks(e, x0, y0, w, h):
    """与 _t_chroma_agg.seg_masks 完全一致的现行口径。"""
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
    return (out or None), r, bw


def seg_conf(e, name):
    kp = e.get('kpts') or []
    if len(kp) < 17:
        return 0.0
    c = min(kp[i][2] for i in SEG_KP[name])
    return float(c) if c >= MIN_CONF else 0.0


TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    META, VMEAN, VCLEAN, CONF, BWD, CBG, NEFF = (z['meta'], z['vmean'], z['vclean'],
                                                 z['conf'], z['bw'], z['cbg'], z['neff'])
    print('读缓存', CACHE.name, '样本', len(META))
else:
    recs = []; vmean = []; vclean = []; conf = []; bwd = []; cbg = []; neff = []
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    n = 0
    while n < min(len(ROWS), LIMIT_FRAMES):
        ok, fr = cap.read()
        if not ok:
            break
        row = ROWS[n]
        n += 1
        if n % 500 == 0:
            print('  ..帧', n, flush=True)
        if (n % STEP) or not row['dets']:
            continue
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        H, W = lab.shape[:2]
        dets = [e for e in row['dets'] if e.get('bbox') and len(e['bbox']) >= 4]
        for e in dets:
            bb = e['bbox']
            g = ground(e['ix'], e['iy'])
            if g is None or not all(map(math.isfinite, g)):
                continue
            padx = max(0.06, 0.35 * (bb[2] - bb[0]) + 0.02)
            pady = max(0.06, 0.35 * (bb[3] - bb[1]) + 0.02)
            x0 = max(0, int((bb[0] - padx) * W)); x1 = min(W, int((bb[2] + padx) * W) + 1)
            y0 = max(0, int((bb[1] - pady) * H)); y1 = min(H, int((bb[3] + pady) * H) + 1)
            if x1 - x0 < 8 or y1 - y0 < 16:
                continue
            ab = lab[y0:y1, x0:x1, 1:3].astype(np.float32) - 128.0
            ch, cw = ab.shape[:2]
            got = seg_masks(e, x0, y0, cw, ch)
            if not got:
                continue
            mf, r, bw = got
            U = np.zeros((ch, cw), np.uint8)
            for m in mf.values():
                U |= m.astype(np.uint8)
            OTH = np.zeros((ch, cw), np.uint8)
            for e2 in dets:
                if e2 is e:
                    continue
                g2 = seg_masks(e2, x0, y0, cw, ch)
                if not g2:
                    continue
                for m in g2[0].values():
                    OTH |= m.astype(np.uint8)
            band = (cv2.dilate(U, ell(3 * r)) > 0) & ~(cv2.dilate(U, ell(r)) > 0)
            band &= ~(OTH > 0)
            bg = np.median(ab[band], axis=0) if band.sum() >= 20 else None

            vm = np.zeros(NS * 2, np.float32); vc = np.zeros(NS * 2, np.float32)
            cf = np.zeros(NS, np.float32); cb = np.zeros(NS, np.float32)
            ne = np.zeros(NS, np.float32)
            any_ok = False
            for j, nm in enumerate(NAMES):
                m = mf.get(nm)
                if m is None or m.sum() < 8:
                    continue
                c = seg_conf(e, nm)
                if c <= 0:
                    continue
                px = ab[m]
                vm[j * 2:j * 2 + 2] = px.mean(axis=0)
                cf[j] = c
                any_ok = True
                if bg is not None:
                    d = np.hypot(px[:, 0] - bg[0], px[:, 1] - bg[1])
                    keep = px[d >= BG_THR]
                    ne[j] = len(keep)
                    if len(keep) >= NEFF_MIN:
                        vc[j * 2:j * 2 + 2] = np.median(keep, axis=0)
                    core = None
                    for k in range(r, 0, -1):
                        cc = cv2.erode(m.astype(np.uint8), ell(k)) > 0
                        if cc.sum() >= max(8, 0.30 * m.sum()):
                            core = cc
                            break
                    if core is None:
                        core = m
                    cm = np.median(ab[core], axis=0)
                    cb[j] = float(np.hypot(cm[0] - bg[0], cm[1] - bg[1]))
                else:
                    ne[j] = len(px); cb[j] = 99.0
            if not any_ok:
                continue
            recs.append((n, e['id'], g[0], g[1]))
            vmean.append(vm); vclean.append(vc); conf.append(cf)
            bwd.append(np.full(NS, bw, np.float32)); cbg.append(cb); neff.append(ne)
    cap.release()
    META = np.array(recs, np.float64)
    VMEAN = np.stack(vmean); VCLEAN = np.stack(vclean); CONF = np.stack(conf)
    BWD = np.stack(bwd); CBG = np.stack(cbg); NEFF = np.stack(neff)
    np.savez(CACHE, meta=META, vmean=VMEAN, vclean=VCLEAN, conf=CONF, bw=BWD, cbg=CBG, neff=NEFF)
    print('已缓存', CACHE.name, '样本', len(META))

fidx = META[:, 0].astype(int); ids = META[:, 1].astype(int)
gx, gy = META[:, 2], META[:, 3]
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
        segs[cur][3] = f; segs[cur][4] += 1
    seg_of[k] = cur
    prev_id = i; prev_f = f

frame_g = {}
for k in range(len(ids)):
    frame_g.setdefault(int(fidx[k]), []).append((int(ids[k]), (gx[k], gy[k])))
pairs = set()
for f, lst in frame_g.items():
    for a in range(len(lst)):
        for b in range(a + 1, len(lst)):
            ia, ib = lst[a][0], lst[b][0]
            if ia == ib:
                continue
            if math.hypot(lst[a][1][0] - lst[b][1][0], lst[a][1][1] - lst[b][1][1]) > FAR_M:
                pairs.add((min(ia, ib), max(ia, ib)))
pairs = sorted(pairs)


def wmedian(vals, wts):
    n_, d = vals.shape
    out = np.zeros(d, np.float32)
    for j in range(d):
        o = np.argsort(vals[:, j])
        cw_ = np.cumsum(wts[o])
        if cw_[-1] <= 0:
            continue
        k = int(np.searchsorted(cw_, cw_[-1] / 2.0))
        out[j] = vals[o[min(k, n_ - 1)], j]
    return out


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def evaluate(VEC, WGT):
    def fp_of(ks):
        V = VEC[ks]; W = WGT[ks]
        fp = np.zeros(NS * 2, np.float32)
        for j in range(NS):
            wj = W[:, j]
            if wj.sum() <= 0:
                continue
            fp[j * 2:j * 2 + 2] = wmedian(V[:, j * 2:j * 2 + 2], wj)
        nn = float(np.linalg.norm(fp))
        return (fp / nn) if nn > 1e-6 else None

    FP = {}
    for s in segs:
        ks = np.where(seg_of == s[0])[0]
        if len(ks) < 3:
            continue
        f = fp_of(ks)
        if f is not None:
            FP[s[0]] = f
    intra = []
    for s in segs:
        ks = np.where(seg_of == s[0])[0]
        if len(ks) < 20:
            continue
        mid = len(ks) // 2
        a = fp_of(ks[:mid]); b = fp_of(ks[mid:])
        if a is not None and b is not None:
            intra.append((ang(a, b), s[1]))
    A = np.array([x[0] for x in intra]) if intra else np.array([])
    inter = []
    for (ia, ib) in pairs:
        sa = [s[0] for s in segs if s[1] == ia and s[0] in FP]
        sb = [s[0] for s in segs if s[1] == ib and s[0] in FP]
        for x in sa:
            for y in sb:
                inter.append(ang(FP[x], FP[y]))
    B = np.array(inter) if inter else np.array([])
    return A, B, intra, len(FP)


def scheme(name, use_clean, far_gate, bg_gate, neff_gate):
    VEC = VCLEAN if use_clean else VMEAN
    W = CONF.copy()
    if far_gate:
        W = W * np.where(BWD < BW_FAR, BW_FAR_W, 1.0).astype(np.float32)
    if bg_gate:
        W = W * (CBG >= BG_THR)
    if neff_gate:
        W = W * (NEFF >= NEFF_FULL)
    W = W.astype(np.float32)
    return name, VEC, W


SCHEMES = [
    scheme('S0 现行(均值+置信度)', False, False, False, False),
    scheme('S1 +框宽门', False, True, False, False),
    scheme('S2 +背景段门', False, False, True, False),
    scheme('S3 +框宽门+背景段门', False, True, True, False),
    scheme('S4 去背景中位+背景段门+像素≥20', True, False, True, True),
    scheme('S5 去背景中位+框宽门+背景段门+像素≥20', True, True, True, True),
]

out = ['变体 %s  帧 %d  人-帧 %d  轨迹段 %d  必异人对 %d'
       % (VAR, int(fidx.max()), len(META), len(segs), len(pairs)), '']
out.append('%-34s %7s | %9s %9s %9s | %9s %9s %9s | %6s %8s %8s'
           % ('策略', '段指纹', '同人中位', '同人p95', '同人最大',
              '异人最小', '异人p5', '异人中位', 'AUC', '错误率', '重叠率'))
res = {}
for (name, VEC, W) in SCHEMES:
    A, B, intra, nfp = evaluate(VEC, W)
    if len(A) == 0 or len(B) == 0:
        out.append('%-34s 样本不足' % name)
        continue
    rng = np.random.default_rng(3)
    A2 = rng.choice(A, size=min(4000, len(A)), replace=False)
    B2 = rng.choice(B, size=min(4000, len(B)), replace=False)
    auc = float((B2[:, None] > A2[None, :]).mean() + 0.5 * (B2[:, None] == A2[None, :]).mean())
    best = (1e9, 0)
    for th in np.arange(5, 90, 1.0):
        e = (A2 > th).mean() + (B2 < th).mean()
        if e < best[0]:
            best = (e, th)
    q = lambda v, p: float(np.sort(v)[min(len(v) - 1, int(len(v) * p))])
    res[name] = (A, B, intra)
    out.append('%-34s %7d | %8.1f° %8.1f° %8.1f° | %8.1f° %8.1f° %8.1f° | %6.3f %7.2f%% %7.1f%%'
               % (name, nfp, q(A, .5), q(A, .95), A.max(), B.min(), q(B, .05), q(B, .5),
                  auc, best[0] * 50, 100 * float((A > B.min()).mean())))

out.append('')
out.append('=== 同人角最大的 5 条轨迹段 ===')
for name, (A, B, intra) in res.items():
    top = sorted(intra, reverse=True)[:5]
    out.append('  %-34s %s' % (name, '  '.join('#%d %.1f°' % (t[1], t[0]) for t in top)))

open(ROOT / '_t_chroma_mask3.txt', 'w', encoding='utf-8').write('\n'.join(out))
print('\n'.join(out))
