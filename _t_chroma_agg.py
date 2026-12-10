# -*- coding: utf-8 -*-
"""多帧聚合色度指纹 · 按连续轨迹段 + 关键点置信度加权（用户 2026-12-07 要求）

用户三条要求：
  1. 「做」—— 多帧聚合（§45 结论：单帧只够候选排序，定身份必须多帧聚合）
  2. 「姿势变化应该无关，因为骨架与姿势一起变化」—— 掩膜跟着关键点走，姿势变了段也跟着变
  3. 「小部分遮挡会干扰，但这时骨架关键点概率也会降低。多帧聚合时，
      关键点概率太低的个别维度就别聚合了，免得污染」
     ⇒ **按段加权**：每段的权重 = 该段两端关键点置信度的较小值；
       置信度 < MIN_CONF 的段权重直接 0（不参与聚合，也不参与比对）。

口径：
  · 段 = 连续轨迹段：同追踪号内，时间上连续（相邻样本帧号差 ≤ GAP_MAX）
  · 指纹 = 段内各帧「加权中值」（逐维独立，权重 = 关键点置信度）
  · 类内 = 同一轨迹段 vs 该追踪号的**另一段**（真·换号/断链后重连）
  · 类间 = 同帧共存且地面距离 > 2 m 的不同追踪号

只读，不改生产代码。缓存 sig/chroma_agg_<变体>.npz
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
MIN_CONF = 0.30          # 与掩膜口径一致
FAR_M = 2.0
GAP_MAX = 30             # 连续轨迹段：相邻样本帧号差 ≤ 30（1 s）
CACHE = ROOT / 'sig' / ('chroma_agg_%s.npz' % VAR)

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

# ★ 每段依赖哪些关键点（用于取置信度做权重）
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


# ---------------- 标定 ----------------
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
        A.append([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.append(u)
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


# ---------------- 掩膜 ----------------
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


def mean_ab(lab, mask):
    if mask is None or mask.sum() < 8:
        return None
    px = lab[mask][:, 1:3].astype(np.float32) - 128.0
    return px.mean(axis=0)


def seg_conf(e, name):
    """★ 该段的权重 = 依赖关键点置信度的最小值（遮挡时关键点概率掉 → 权重掉）。"""
    kp = e.get('kpts') or []
    if len(kp) < 17:
        return 0.0
    need = SEG_KP[name]
    c = min(kp[i][2] for i in need)
    return float(c) if c >= MIN_CONF else 0.0


# ---------------- 载入追踪 ----------------
TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']
print('变体 %s  追踪号 %d  重连 %d  帧 %d' % (VAR, TR['nIds'], TR['nRelink'], len(ROWS)))

frames = []
for r in ROWS:
    lst = []
    for e in r['dets']:
        g = ground(e['ix'], e['iy'])
        if g is None or not all(map(math.isfinite, g)):
            continue
        lst.append((e['id'], e, g))
    frames.append((r['t'], lst))

# ---------------- 逐帧：色度 + 权重 ----------------
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    META = z['meta']; VEC = z['vec']; WGT = z['wgt']
    print('读缓存', CACHE.name, ' 样本', len(META))
else:
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    recs = []; vecs = []; wgts = []
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok or n >= len(frames):
            break
        t, lst = frames[n]
        if lst:
            lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
            H, W = lab.shape[:2]
            for (i, e, g) in lst:
                bb = e.get('bbox')
                if not bb or len(bb) < 4:
                    continue
                pad = 0.06
                x0 = max(0, int((bb[0] - pad) * W)); x1 = min(W, int((bb[2] + pad) * W) + 1)
                y0 = max(0, int((bb[1] - pad) * H)); y1 = min(H, int((bb[3] + pad) * H) + 1)
                if x1 - x0 < 8 or y1 - y0 < 16:
                    continue
                crop = lab[y0:y1, x0:x1]
                ch, cw = crop.shape[:2]
                mf = seg_masks(e, x0, y0, cw, ch)
                if not mf:
                    continue
                v = np.zeros(NS * 2, np.float32)
                w = np.zeros(NS, np.float32)
                for j, nm in enumerate(NAMES):
                    c = mean_ab(crop, mf.get(nm))
                    if c is None:
                        continue
                    v[j * 2:j * 2 + 2] = c
                    w[j] = seg_conf(e, nm)      # ★ 置信度加权
                if w.sum() <= 0:
                    continue
                recs.append((n, i, g[0], g[1]))
                vecs.append(v); wgts.append(w)
        n += 1
    cap.release()
    META = np.array(recs, np.float64)
    VEC = np.stack(vecs).astype(np.float32)
    WGT = np.stack(wgts).astype(np.float32)
    np.savez(CACHE, meta=META, vec=VEC, wgt=WGT)
    print('已缓存', CACHE.name, ' 样本', len(META))

fidx = META[:, 0].astype(int)
ids = META[:, 1].astype(int)
gx, gy = META[:, 2], META[:, 3]
print('逐帧样本 %d 条（%d 个追踪号）' % (len(ids), len(set(ids.tolist()))))

# ---------------- 连续轨迹段 ----------------
# 同追踪号内，帧号差 ≤ GAP_MAX 视为同一段
order = np.lexsort((fidx, ids))
seg_of = np.zeros(len(ids), np.int32)
segs = []            # (seg_id, track_id, 起, 止, 帧数)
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
segs = [s for s in segs]
print('连续轨迹段 %d 个（追踪号 %d 个）' % (len(segs), len(set(ids.tolist()))))
lens = sorted(s[4] for s in segs)
print('  段长（帧）中位 %d，p90 %d，最长 %d，≤5 帧的短段 %d 个'
      % (lens[len(lens) // 2], lens[int(len(lens) * 0.9)], lens[-1],
         sum(1 for x in lens if x <= 5)))


def wmedian(vals, wts):
    """逐维加权中值。vals (n,d) wts (n,)"""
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


# ---------------- 段指纹（两种：等权 / 置信度加权） ----------------
def build_fp(weighted):
    FP = {}; SEG_W = {}
    for s in segs:
        sid, tid, f0, f1, n = s
        ks = np.where(seg_of == sid)[0]
        if len(ks) < 3:
            continue
        V = VEC[ks]
        W = WGT[ks]                                   # (n, NS)
        fp = np.zeros(NS * 2, np.float32)
        sw = np.zeros(NS, np.float32)
        for j in range(NS):
            wj = W[:, j] if weighted else (W[:, j] > 0).astype(np.float32)
            if wj.sum() <= 0:
                continue
            fp[j * 2:j * 2 + 2] = wmedian(V[:, j * 2:j * 2 + 2], wj)
            sw[j] = 1.0
        nn = float(np.linalg.norm(fp))
        if nn > 1e-6:
            FP[sid] = fp / nn
            SEG_W[sid] = sw
    return FP, SEG_W


FP_EQ, W_EQ = build_fp(False)
FP_CW, W_CW = build_fp(True)
print('段指纹：等权 %d 个，置信度加权 %d 个' % (len(FP_EQ), len(FP_CW)))


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


# ---------------- 类内：★ 追踪号禁止复用后，一个号只对应一段（45 号 = 45 段），
#     所以「同一追踪号的不同段」不存在。改用**同一条轨迹段切成前后两半**当类内
#     —— 同一个人的两个不同时段，这才是真正要区分「同一人」的情形。 ----------------
def half_fp(FP_unused, weighted, min_len=20):
    """把每段按时间切成前后两半，各算一份指纹。返回 [(seg_id, 前半指纹, 后半指纹)]。"""
    out = []
    for s in segs:
        sid, tid, f0, f1, n = s
        ks = np.where(seg_of == sid)[0]
        if len(ks) < min_len:
            continue
        mid = len(ks) // 2
        halves = []
        ok = True
        for part in (ks[:mid], ks[mid:]):
            V = VEC[part]; W = WGT[part]
            fp = np.zeros(NS * 2, np.float32)
            for j in range(NS):
                wj = W[:, j] if weighted else (W[:, j] > 0).astype(np.float32)
                if wj.sum() <= 0:
                    continue
                fp[j * 2:j * 2 + 2] = wmedian(V[:, j * 2:j * 2 + 2], wj)
            nn = float(np.linalg.norm(fp))
            if nn <= 1e-6:
                ok = False; break
            halves.append(fp / nn)
        if ok:
            out.append((sid, halves[0], halves[1]))
    return out


def intra(weighted):
    h = half_fp(None, weighted)
    return np.array([ang(a, b) for (_, a, b) in h])


# ---------------- 类间：同帧共存且地面距离 > 2 m 的不同追踪号 ----------------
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
print('必为不同人的追踪号对 %d 个' % len(pairs))


def inter_pairs(FP):
    out = []
    for (ia, ib) in pairs:
        sa = [s[0] for s in segs if s[1] == ia and s[0] in FP]
        sb = [s[0] for s in segs if s[1] == ib and s[0] in FP]
        for x in sa:
            for y in sb:
                out.append(ang(FP[x], FP[y]))
    return np.array(out)


def report(name, FP, weighted):
    A = intra(weighted); B = inter_pairs(FP)
    if len(A) == 0 or len(B) == 0:
        print('  %s：样本不足（类内 %d / 类间 %d）' % (name, len(A), len(B)))
        return None
    # AUC（类间 > 类内 的概率）
    rng = np.random.default_rng(3)
    A2 = rng.choice(A, size=min(4000, len(A)), replace=False)
    B2 = rng.choice(B, size=min(4000, len(B)), replace=False)
    auc = float((B2[:, None] > A2[None, :]).mean() + 0.5 * (B2[:, None] == A2[None, :]).mean())
    best = (1e9, 0)
    for th in np.arange(5, 90, 1.0):
        e = (A2 > th).mean() + (B2 < th).mean()
        if e < best[0]:
            best = (e, th)
    q = lambda v, p: float(np.sort(v)[int(len(v) * p)])
    print('  %-22s 类内 n=%-5d 中位 %5.1f° p95 %5.1f°  |  类间 n=%-5d 最小 %5.1f° p5 %5.1f° 中位 %5.1f°'
          '  |  AUC %.3f  最佳阈值 %.0f° 错误率 %.2f%%'
          % (name, len(A), q(A, .5), q(A, .95), len(B), B.min(), q(B, .05), q(B, .5),
             auc, best[1], best[0] * 50))
    return auc, best[0] * 50


print('\n=== 段级指纹（多帧聚合）区分度 ===')
r1 = report('等权中值（34 段）', FP_EQ, False)
r2 = report('★置信度加权中值', FP_CW, True)

# ---------------- 聚合帧数的影响 ----------------
print('\n=== 聚合帧数对类内稳定性的影响（置信度加权）===')
print('%-14s %10s %12s %12s' % ('每段取帧数', '类内中位', '类内p95', '类间最小'))
for cap_n in (1, 3, 8, 20, 60, 9999):
    FPc = {}
    for s in segs:
        sid, tid, f0, f1, n = s
        ks = np.where(seg_of == sid)[0]
        if len(ks) < 3:
            continue
        if cap_n < 9999:
            step = max(1, len(ks) // cap_n)
            ks = ks[::step][:cap_n]
        V = VEC[ks]; W = WGT[ks]
        fp = np.zeros(NS * 2, np.float32)
        for j in range(NS):
            wj = W[:, j]
            if wj.sum() <= 0:
                continue
            fp[j * 2:j * 2 + 2] = wmedian(V[:, j * 2:j * 2 + 2], wj)
        nn = float(np.linalg.norm(fp))
        if nn > 1e-6:
            FPc[sid] = fp / nn
    A = intra(weighted=True); B = inter_pairs(FPc)
    if len(A) == 0 or len(B) == 0:
        continue
    q = lambda v, p: float(np.sort(v)[int(len(v) * p)])
    lab = '全部' if cap_n >= 9999 else str(cap_n)
    print('%-14s %10.1f° %11.1f° %11.1f°' % (lab, q(A, .5), q(A, .95), B.min()))

# ---------------- 关键对比：同一人前后两半 vs 不同人 ----------------
print('\n=== ★ 同一人（段内前后两半）vs 不同人 ===')
for nm, w in (('等权', False), ('置信度加权', True)):
    A = intra(w)
    B = inter_pairs(FP_CW if w else FP_EQ)
    q = lambda v, p: float(np.sort(v)[int(len(v) * p)])
    print('  %-12s 同一人 n=%-4d 中位 %5.1f° p95 %5.1f° 最大 %5.1f°  |  '
          '不同人 n=%-4d 最小 %5.1f° p5 %5.1f° 中位 %5.1f°'
          % (nm, len(A), q(A, .5), q(A, .95), A.max(), len(B), B.min(), q(B, .05), q(B, .5)))
    ov = float((A > B.min()).mean())
    print('               同一人里超过「不同人最小角」的比例：%.1f%%（越低越好）' % (100 * ov))


# ---------------- 最难的几对（类间角最小的 8 对） ----------------
print('\n=== 类间角最小的 8 对 ===')
rows = []
for (ia, ib) in pairs:
    sa = [s[0] for s in segs if s[1] == ia and s[0] in FP_CW]
    sb = [s[0] for s in segs if s[1] == ib and s[0] in FP_CW]
    for x in sa:
        for y in sb:
            rows.append((ang(FP_CW[x], FP_CW[y]), ia, ib, x, y))
rows.sort()
for (a, ia, ib, x, y) in rows[:8]:
    sx = [s for s in segs if s[0] == x][0]
    sy = [s for s in segs if s[0] == y][0]
    print('  #%d/#%d  %.1f°   段长 %d / %d 帧   %s–%s  /  %s–%s'
          % (ia, ib, a, sx[4], sy[4], fmt(sx[2]/30.0), fmt(sx[3]/30.0),
             fmt(sy[2]/30.0), fmt(sy[3]/30.0)))

# ---------------- 权重有效性：被降权的段占比 ----------------
print('\n=== 置信度加权实际影响 ===')
tot = WGT.size
zero = int((WGT <= 0).sum())
low = int(((WGT > 0) & (WGT < 0.6)).sum())
print('  段-帧 总数 %d；置信度 < %.2f 被剔除 %.1f%%；0.30~0.60 被降权 %.1f%%'
      % (tot, MIN_CONF, 100.0 * zero / tot, 100.0 * low / tot))
print('  ⇒ 遮挡帧的段不参与聚合，避免污染（用户要求）')
