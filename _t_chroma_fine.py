# -*- coding: utf-8 -*-
"""细分段色度指纹 · 逐帧区分度实测（用户 2026-12-07 要求）

用户要求：
  1. 「现在的色度指纹向量能做到多少区分度？用 170 s 里面场上出现过的每个人的每帧来计算」
     ⇒ 不再用「跨帧中值指纹」，改成**逐帧指纹**，比较
        同一人不同帧（类内） vs  同帧共存且地面距离 > 2 m 的不同人（类间）。
  2. 「每段再拆分：躯干按靠近髋的距离分 4 段，大臂按靠近肘的距离分 3 段……
     头分上下两段（区别头发），脚两段（鞋子和袜子）」

本脚本的部位（共 34 段 × (a,b) = 68 维）：
  torso 4（肩→髋四等分，越靠髋编号越大）
  uarmL/R 3（肩→肘，靠近肘编号大）   farmL/R 3（肘→腕）
  thighL/R 3（髋→膝）                shinL/R 3（膝→踝）
  footL/R 2（踝以上=袜子，踝以下=鞋）  head 2（上半=头发，下半=脸）

对照口径：
  strip_ab  §42 的竖线（每行对整条带取横向均值，会被背景冲淡）
  seg10_eq  上一版 10 段（躯干 1 / 四肢各 1 / 头 1）
  fine_eq   34 段，各段先归一化再拼接（权重相等）
  fine_raw  34 段，原始 (a,b) 偏差拼接（色度强的段权重大）

追踪结果来自 `_t_tracks_new_<变体>.json`（页面原函数 trackRows，追踪号已禁止复用）。
只读，不改生产代码。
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
CACHE = ROOT / 'sig' / ('chroma_fine_%s.npz' % VAR)

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

LIMB = [('uarm', SHO_L, ELB_L, SHO_R, ELB_R, 3),
        ('farm', ELB_L, WRI_L, ELB_R, WRI_R, 3),
        ('thigh', HIP_L, KNE_L, HIP_R, KNE_R, 3),
        ('shin', KNE_L, ANK_L, KNE_R, ANK_R, 3)]
FOOT = [('foot', ANK_L, ANK_R, 2)]

# 段名顺序（固定）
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
N10 = ['torso', 'uarmL', 'uarmR', 'farmL', 'farmR',
       'thighL', 'thighR', 'shinL', 'shinR', 'head']
IDX = {n: i for i, n in enumerate(NAMES)}


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# ---------------- 标定 / 地面换算（必须对单应求逆） ----------------
st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
KEY = [k for k in st if 'annot.mp4' in k][0]


def _len(l):
    return math.hypot(l['p2'][0] - l['p1'][0], l['p2'][1] - l['p1'][1])


LN = {}
for l in st[KEY]['court']['lines']:
    if l['type'] not in LN or _len(l) > _len(LN[l['type']]):
        LN[l['type']] = l


def leq(l):
    x1, y1 = l['p1']
    x2, y2 = l['p2']
    return (y2 - y1, x1 - x2, x2 * y1 - x1 * y2)


def inter(a, b):
    a1, b1, c1 = leq(a)
    a2, b2, c2 = leq(b)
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
    """在裁图坐标系里造 34 段掩膜。返回 {段名: bool 掩膜}。"""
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
    # 躯干 4 段
    if all(i in P for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        for j in range(4):
            t0, t1 = j / 4.0, (j + 1) / 4.0
            poly = np.array([lerp(P[SHO_L], P[HIP_L], t0), lerp(P[SHO_R], P[HIP_R], t0),
                             lerp(P[SHO_R], P[HIP_R], t1), lerp(P[SHO_L], P[HIP_L], t1)],
                            np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 1)
            out['torso%d' % j] = m.astype(bool)
    # 四肢：线段再切 n 段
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
    # 脚：踝以上=袜子，踝以下=鞋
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
    # 头：上半=头发，下半=脸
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


def seg10_masks(e, x0, y0, w, h):
    """上一版 10 段（不细分）。"""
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
            P[i] = (int(round(kp[i][0] * VW - x0)), int(round(kp[i][1] * VH - y0)))
    out = {}
    r = max(3, int(round(bw * 0.09)))
    if all(i in P for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.array([P[SHO_L], P[SHO_R], P[HIP_R], P[HIP_L]], np.int32)], 1)
        out['torso'] = m.astype(bool)
    for base, aL, bL, aR, bR, _ in LIMB:
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            if a in P and b in P:
                m = np.zeros((h, w), np.uint8)
                cv2.line(m, P[a], P[b], 1, thickness=2 * r)
                out['%s%s' % (base, side)] = m.astype(bool)
    hp = [P[i] for i in (NOSE, EYE_L, EYE_R, EAR_L, EAR_R) if i in P]
    if hp:
        cx = int(np.mean([p[0] for p in hp])); cy = int(np.mean([p[1] for p in hp]))
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (cx, cy), max(4, int(round(bh * 0.06))), 1, -1)
        out['head'] = m.astype(bool)
    return out or None


def torso_band(e):
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) >= 17:
        sh = [kp[i] for i in (SHO_L, SHO_R) if kp[i][2] >= MIN_CONF]
        hp = [kp[i] for i in (HIP_L, HIP_R) if kp[i][2] >= MIN_CONF]
        if sh and hp:
            x0 = min(p[0] for p in sh) * VW; x1 = max(p[0] for p in sh) * VW
            y0 = float(np.mean([p[1] for p in sh])) * VH
            y1 = float(np.mean([p[1] for p in hp])) * VH
            cx, hw = (x0 + x1) / 2, (x1 - x0) / 2 * 0.75
            return [cx - hw, cx + hw, y0, y1]
    if bb and len(bb) >= 4:
        x0, y0, x1, y1 = bb[0] * VW, bb[1] * VH, bb[2] * VW, bb[3] * VH
        cx, hw = (x0 + x1) / 2, (x1 - x0) / 2 * 0.75
        return [cx - hw, cx + hw, y0 + 0.18 * (y1 - y0), y0 + 0.52 * (y1 - y0)]
    return None


NB, TRIM = 16, 0.12


def strip_ab(lab, band, x0c, y0c, w, h):
    bx0, bx1, by0, by1 = band[0] - x0c, band[1] - x0c, band[2] - y0c, band[3] - y0c
    x0 = max(0, int(round(bx0))); x1 = min(w - 1, int(round(bx1)))
    y0 = max(0, int(round(by0))); y1 = min(h - 1, int(round(by1)))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    mx = int(round((x1 - x0) * TRIM))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, 1:3].astype(np.float32)
    prof = sub.mean(axis=1) - 128.0
    yi = np.linspace(0, prof.shape[0] - 1, NB)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, prof.shape[0] - 1)
    fr = (yi - lo)[:, None]
    v = (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def mean_ab(lab, mask):
    if mask is None or mask.sum() < 8:
        return None
    px = lab[mask][:, 1:3].astype(np.float32) - 128.0
    return px.mean(axis=0)


# ---------------- 载入追踪 ----------------
TR = json.load(open(ROOT / ('_t_tracks_new_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']
print('变体 %s  追踪号 %d  重连 %d  帧 %d' % (VAR, TR['nIds'], TR['nRelink'], len(ROWS)))

# 每帧的 (id, 检测, 地面)
frames = []
for r in ROWS:
    lst = []
    for e in r['dets']:
        g = ground(e['ix'], e['iy'])
        if g is None or not all(map(math.isfinite, g)):
            continue
        lst.append((e['id'], e, g))
    frames.append((r['t'], lst))

# ---------------- 逐帧指纹 ----------------
MODES = ['strip_ab', 'seg10_eq', 'fine_eq', 'fine_raw']
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    FP = {m: z[m] for m in MODES}
    META = z['meta']
    print('指纹读缓存', CACHE.name)
else:
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    recs = []          # (frame_idx, id, ground)
    vecs = {m: [] for m in MODES}
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if n >= len(frames):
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
                # strip_ab
                band = torso_band(e)
                f = strip_ab(crop, band, x0, y0, cw, ch) if band else None
                # seg10
                m10 = seg10_masks(e, x0, y0, cw, ch)
                v10 = np.zeros(len(N10) * 2, np.float32)
                if m10:
                    for j, nm in enumerate(N10):
                        c = mean_ab(crop, m10.get(nm))
                        if c is not None:
                            nn = float(np.linalg.norm(c))
                            if nn > 1e-6:
                                v10[j * 2:j * 2 + 2] = c / nn
                # fine 34 段
                mf = seg_masks(e, x0, y0, cw, ch)
                vraw = np.zeros(len(NAMES) * 2, np.float32)
                veq = np.zeros(len(NAMES) * 2, np.float32)
                if mf:
                    for j, nm in enumerate(NAMES):
                        c = mean_ab(crop, mf.get(nm))
                        if c is not None:
                            vraw[j * 2:j * 2 + 2] = c
                            nn = float(np.linalg.norm(c))
                            if nn > 1e-6:
                                veq[j * 2:j * 2 + 2] = c / nn
                if f is None and not m10 and not mf:
                    continue
                recs.append((n, i, g))
                vecs['strip_ab'].append(f if f is not None else np.zeros(NB * 2, np.float32))
                vecs['seg10_eq'].append(v10)
                vecs['fine_eq'].append(veq)
                vecs['fine_raw'].append(vraw)
        n += 1
    cap.release()
    META = np.array([(a, b, c[0], c[1]) for (a, b, c) in recs], np.float64)
    FP = {}
    for m in MODES:
        V = np.stack(vecs[m]).astype(np.float32)
        nn = np.linalg.norm(V, axis=1, keepdims=True)
        nn[nn < 1e-6] = 1.0
        FP[m] = V / nn
    np.savez(CACHE, meta=META, **FP)
    print('指纹已缓存', CACHE.name, ' 样本', len(META))

fidx = META[:, 0].astype(int)
ids = META[:, 1].astype(int)
gx, gy = META[:, 2], META[:, 3]
print('逐帧指纹样本 %d 条（%d 个追踪号）' % (len(ids), len(set(ids.tolist()))))

# ---------------- 段可用率 ----------------
V = FP['fine_raw']
avail = np.abs(V).reshape(len(V), -1, 2).sum(axis=2) > 1e-6     # (样本, 段)
print('\n=== 34 段可用率（该段掩膜有 ≥8 像素） ===')
line = []
for j, nm in enumerate(NAMES):
    a = avail[:, j]
    line.append('%s %.0f%%' % (nm, 100.0 * a.mean()))
for k in range(0, len(line), 8):
    print('  ' + '  '.join(line[k:k + 8]))


# ---------------- 类内 / 类间 ----------------
def angs(A, B):
    c = np.clip((A * B).sum(axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(c))


rng = np.random.default_rng(7)
# 类内：同一追踪号的不同帧
byid = {}
for k, i in enumerate(ids):
    byid.setdefault(int(i), []).append(k)
intra_a, intra_b = [], []
for i, ks in byid.items():
    if len(ks) < 2:
        continue
    ks = np.array(ks)
    m = min(len(ks) * 3, 300)
    a = rng.choice(ks, m); b = rng.choice(ks, m)
    ok = a != b
    intra_a.append(a[ok]); intra_b.append(b[ok])
intra_a = np.concatenate(intra_a); intra_b = np.concatenate(intra_b)
print('\n类内样本对 %d' % len(intra_a))

# 类间：同帧共存且地面距离 > 2 m
inter_a, inter_b = [], []
for f in np.unique(fidx):
    ks = np.where(fidx == f)[0]
    if len(ks) < 2:
        continue
    for a in range(len(ks)):
        for b in range(a + 1, len(ks)):
            if ids[ks[a]] == ids[ks[b]]:
                continue
            if math.hypot(gx[ks[a]] - gx[ks[b]], gy[ks[a]] - gy[ks[b]]) > FAR_M:
                inter_a.append(ks[a]); inter_b.append(ks[b])
inter_a = np.array(inter_a); inter_b = np.array(inter_b)
if len(inter_a) > 200000:
    sel = rng.choice(len(inter_a), 200000, replace=False)
    inter_a, inter_b = inter_a[sel], inter_b[sel]
print('类间样本对 %d（同帧共存且地面距离 > %.1f m）' % (len(inter_a), FAR_M))


def stats(m):
    A = FP[m]
    ia = angs(A[intra_a], A[intra_b])
    ie = angs(A[inter_a], A[inter_b])
    # AUC：随机抽一对类内 + 一对类间，类间角更大的概率
    n = min(len(ia), len(ie), 200000)
    s1 = rng.choice(len(ia), n); s2 = rng.choice(len(ie), n)
    auc = float((ie[s2] > ia[s1]).mean() + 0.5 * (ie[s2] == ia[s1]).mean())
    # 最佳阈值
    ths = np.linspace(0, 180, 361)
    best = (1e9, 0)
    for th in ths:
        err = 0.5 * ((ia > th).mean() + (ie <= th).mean())
        if err < best[0]:
            best = (err, th)
    return dict(intra_med=float(np.median(ia)), intra_p95=float(np.percentile(ia, 95)),
                inter_min=float(ie.min()), inter_p5=float(np.percentile(ie, 5)),
                inter_med=float(np.median(ie)), auc=auc, err=best[0], th=best[1],
                dim=A.shape[1])


print('\n=== 逐帧区分度（角度，越大越不同） ===')
print('%-10s %5s | %8s %8s | %8s %8s %8s | %6s %8s %7s'
      % ('口径', '维数', '类内中位', '类内p95', '类间最小', '类间p5', '类间中位',
         'AUC', '最佳阈值', '错误率'))
for m in MODES:
    s = stats(m)
    print('%-10s %5d | %8.1f %8.1f | %8.1f %8.1f %8.1f | %6.3f %8.1f %6.2f%%'
          % (m, s['dim'], s['intra_med'], s['intra_p95'], s['inter_min'], s['inter_p5'],
             s['inter_med'], s['auc'], s['th'], 100 * s['err']))

# ---------------- 每对追踪号的「最小角」 ----------------
print('\n=== 每对追踪号（共存 ≥ 60 帧）的角度中位，列出最小的 12 对 ===')
pair = {}
for a, b in zip(inter_a, inter_b):
    key = (min(int(ids[a]), int(ids[b])), max(int(ids[a]), int(ids[b])))
    pair.setdefault(key, []).append((a, b))
rows = []
for key, lst in pair.items():
    if len(lst) < 60:
        continue
    aa = np.array([x[0] for x in lst]); bb = np.array([x[1] for x in lst])
    row = [key, len(lst)]
    for m in MODES:
        row.append(float(np.median(angs(FP[m][aa], FP[m][bb]))))
    rows.append(row)
rows.sort(key=lambda r: r[2 + MODES.index('fine_eq')])
print('%-12s %6s' % ('对', '共存帧') + ''.join('%12s' % m for m in MODES))
for r in rows[:12]:
    print('%-12s %6d' % ('#%d/#%d' % r[0], r[1]) + ''.join('%11.1f°' % v for v in r[2:]))
print('共存 ≥60 帧的追踪号对：%d 个' % len(rows))
