# -*- coding: utf-8 -*-
"""分段取色指纹（用户 2026-12-07 的想法）：躯干一色、左上臂一色……构成多维向量。

用户原话：「分段取色：躯干一色，左上臂一色....，构成多维向量。好处是避免姿势扰动。」

背景：§42 用「整条躯干带竖向 16 行 (a,b) 均值」当指纹，结论是「同队两人分不开」。
但抽帧看图发现 4 人衣着差异极大（蓝黄球衣 / 深灰+浅灰长裤 / 黑白拼接 / 粉色），
真正原因是**背景冲淡**：每行对整条带取横向均值，衣服只占中间一段时两侧场地/挡板被平均进来；
同半场的人背景相同 ⇒ 指纹趋同于背景色。

本脚本两件事一起改：
  ① **抠人形**：用 17 关键点构造骨架掩膜（躯干四边形 + 四肢粗线段 + 头圆），
     只在掩膜内取色 → 排除背景。
  ② **分段**：每个身体部位各取一色，拼成多维向量 → 避免「手臂挡在躯干前」这类姿势扰动。

部位（10 段）：
  torso 躯干 / uarmL 左上臂 / uarmR 右上臂 / farmL 左前臂 / farmR 右前臂 /
  thighL 左大腿 / thighR 右大腿 / shinL 左小腿 / shinR 右小腿 / head 头
指纹 = 每段的 (a,b) 均值拼接（各段先各自归一化再拼接，权重相等），跨帧取中值。

对照口径（同一个判据下比）：
  strip_ab   §42 用的竖线（会被背景冲淡）
  torso_mask 躯干掩膜内 (a,b) —— 只加抠人形，不分段
  seg_mask   10 段掩膜向量 —— 抠人形 + 分段

判据同 §42：同帧共存且地面距离中位 > 2 m ⇒ 必为不同人（地面换算必须对单应求逆）。
只读，不改任何生产代码。缓存 sig/chroma_seg_<变体>.npz。
"""
import json
import math
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
NB = 16
TRIM = 0.12
MIN_CONF = 0.30
FAR_M = 2.0
PER_TRACK = 24
CACHE = ROOT / 'sig' / ('chroma_seg_%s.npz' % VAR)

# COCO 17 关键点下标
NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

# 部位 → 关键点对（线段）
SEGS = {
    'torso':  None,                                   # 四边形，特殊处理
    'uarmL':  (SHO_L, ELB_L),
    'uarmR':  (SHO_R, ELB_R),
    'farmL':  (ELB_L, WRI_L),
    'farmR':  (ELB_R, WRI_R),
    'thighL': (HIP_L, KNE_L),
    'thighR': (HIP_R, KNE_R),
    'shinL':  (KNE_L, ANK_L),
    'shinR':  (KNE_R, ANK_R),
    'head':   None,                                   # 圆，特殊处理
}
SEG_ORDER = ['torso', 'uarmL', 'uarmR', 'farmL', 'farmR',
             'thighL', 'thighR', 'shinL', 'shinR', 'head']


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# ---------------- 相机（地面换算必须求逆） ----------------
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
NET = CL / 2


def ground(nx, ny):
    v = Hg_inv @ np.array([nx, ny, 1.0])
    if abs(v[2]) < 1e-12:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


# ---------------- 取色 ----------------
def strip_ab(lab, band):
    """§42 的旧口径：竖向 16 行、每行对整条带取横向均值（会被背景冲淡）。"""
    x0, x1, y0, y1 = band
    x0 = max(0, int(round(x0))); x1 = min(int(VW) - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(int(VH) - 1, int(round(y1)))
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


def seg_color(lab, mask):
    """掩膜内所有像素的 (a,b) 均值（不逐行平均，避免行内混入背景）。"""
    if mask is None or mask.sum() < 12:
        return None
    px = lab[mask][:, 1:3].astype(np.float32) - 128.0
    v = px.mean(axis=0)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def torso_band(e):
    """旧口径的躯干带（肩→髋，肩宽 0.75 倍）。"""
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


def masks_of(e, H, W):
    """按关键点造 10 段的人体掩膜。返回 {部位: bool 掩膜}；造不出返回 None。"""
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
            P[i] = (int(round(kp[i][0] * VW)), int(round(kp[i][1] * VH)))
    out = {}
    # 躯干：肩L-肩R-髋R-髋L 四边形
    if all(i in P for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        m = np.zeros((H, W), np.uint8)
        poly = np.array([P[SHO_L], P[SHO_R], P[HIP_R], P[HIP_L]], np.int32)
        cv2.fillPoly(m, [poly], 1)
        out['torso'] = m.astype(bool)
    # 四肢：粗线段（半径按框宽比例，躯干/远端都够粗）
    r = max(3, int(round(bw * 0.09)))
    for name, seg in SEGS.items():
        if seg is None:                 # torso / head 已在上面单独处理
            continue
        a, b = seg
        if a not in P or b not in P:
            continue
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, P[a], P[b], 1, thickness=2 * r)
        out[name] = m.astype(bool)
    # 头：鼻/眼/耳 的中点为圆心
    hp = [P[i] for i in (NOSE, EYE_L, EYE_R, EAR_L, EAR_R) if i in P]
    if hp:
        cx = int(np.mean([p[0] for p in hp])); cy = int(np.mean([p[1] for p in hp]))
        rr = max(4, int(round(bh * 0.06)))
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (cx, cy), rr, 1, -1)
        out['head'] = m.astype(bool)
    return out if out else None


def ang(v1, v2):
    c = float(np.dot(v1, v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------- 载入 ----------------
TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

trk = {}
for r in ROWS:
    t = r['t']
    for e in r['dets']:
        g = ground(e['ix'], e['iy'])
        if g is None or not all(map(math.isfinite, g)):
            continue
        if abs(g[0]) > 20 or g[1] < -15 or g[1] > 30:
            continue
        trk.setdefault(e['id'], []).append((t, e, g))

ids = sorted(trk)
frame_g = {}
for i in ids:
    for (t, _, g) in trk[i]:
        frame_g.setdefault(round(t, 3), []).append((i, g))
span = {i: (min(x[0] for x in trk[i]), max(x[0] for x in trk[i]), len(trk[i])) for i in ids}
ymed = {i: float(np.median([g[1] for (_, _, g) in trk[i]])) for i in ids}

# ---------------- 指纹（带缓存） ----------------
MODES = ['strip_ab', 'torso_mask', 'seg_mask']
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    FP = {m: {int(k): v for k, v in zip(z['ids'], z[m])} for m in MODES}
    print('指纹读缓存')
else:
    want = {}
    for i in ids:
        lst = trk[i]
        if len(lst) > PER_TRACK:
            idx = np.linspace(0, len(lst) - 1, PER_TRACK).round().astype(int)
            lst = [lst[j] for j in sorted(set(idx.tolist()))]
        for (t, e, _) in lst:
            want.setdefault(round(t, 3), []).append((i, e))
    want_t = sorted(want)
    print('需要解码 %d 帧' % len(want_t))
    store = {m: {} for m in MODES}
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ws = set(want_t)
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = round(n / fps, 3)
        n += 1
        if t > want_t[-1] + 0.1:
            break
        if t not in ws:
            continue
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        H, W = lab.shape[:2]
        for (i, e) in want[t]:
            # ① 旧竖线
            band = torso_band(e)
            if band is not None:
                f = strip_ab(lab, band)
                if f is not None:
                    store['strip_ab'].setdefault(i, []).append(f)
            # ② / ③ 掩膜
            ms = masks_of(e, H, W)
            if not ms:
                continue
            if 'torso' in ms:
                f = seg_color(lab, ms['torso'])
                if f is not None:
                    store['torso_mask'].setdefault(i, []).append(f)
            parts = {}
            for name in SEG_ORDER:
                if name not in ms:
                    continue
                f = seg_color(lab, ms[name])
                if f is not None:
                    parts[name] = f
            if len(parts) >= 4:                        # 至少 4 段可用才记这一帧
                store['seg_mask'].setdefault(i, []).append(parts)
    cap.release()
    FP = {}
    for m in MODES:
        d = {}
        for i, lst in store[m].items():
            if m != 'seg_mask':
                v = np.median(np.stack(lst), axis=0)
            else:
                # ★ 各段独立跨帧取中值（可用帧数各不相同，不能整条向量取中值）；
                #   缺失段填零向量 = 权重 0，不参与角度计算。
                vec = []
                for name in SEG_ORDER:
                    vals = [fr[name] for fr in lst if name in fr]
                    if len(vals) >= 3:
                        v2 = np.median(np.stack(vals), axis=0)
                        n2 = float(np.linalg.norm(v2))
                        vec.append(v2 / n2 if n2 > 1e-6 else np.zeros(2, np.float32))
                    else:
                        vec.append(np.zeros(2, np.float32))
                v = np.concatenate(vec)
            nn = float(np.linalg.norm(v))
            if nn > 1e-6:
                d[i] = (v / nn).astype(np.float32)
        FP[m] = d
    np.savez(CACHE, ids=np.array(sorted(FP['strip_ab'])),
             **{m: np.stack([FP[m][i] for i in sorted(FP[m])]) for m in MODES})
    print('指纹算完并缓存')

for m in MODES:
    print('  %-11s 有指纹 %d / %d 条轨迹' % (m, len(FP[m]), len(ids)))


# ---------------- 必为不同人对 ----------------
def same_half(a, b):
    return (ymed[a] < NET) == (ymed[b] < NET)


pairs = []
for a in range(len(ids)):
    for b in range(a + 1, len(ids)):
        ia, ib = ids[a], ids[b]
        ds = []
        for t, lst in frame_g.items():
            ga = [g for (i, g) in lst if i == ia]
            gb = [g for (i, g) in lst if i == ib]
            if ga and gb:
                ds.append(min(math.hypot(x[0] - y[0], x[1] - y[1]) for x in ga for y in gb))
        if not ds:
            continue
        dm = float(np.median(ds))
        # ★ 共存时长必须够（≥ 2 s = 60 帧）：换号瞬间的重复检测会造成「同一人
        #   两条轨迹短暂共存」，这种对不该算「必为不同人」（第一版就栽在这）。
        if len(ds) < 60:
            continue
        if dm > FAR_M:
            pairs.append((ia, ib, dm, same_half(ia, ib), len(ds)))

print('\n必为不同人对 %d 个（同队 %d / 跨队 %d）'
      % (len(pairs), sum(1 for p in pairs if p[3]), sum(1 for p in pairs if not p[3])))
print()
print('%-12s | %-30s | %-30s' % ('口径', '同队（最关键）', '跨队'))
print('%-12s | %-30s | %-30s' % ('', 'min / p10 / <20°占比', 'min / p10 / <20°占比'))
print('-' * 78)
res = {}
for m in MODES:
    d = FP[m]
    row = []
    for flag in (True, False):
        v = np.array([ang(d[ia], d[ib]) for (ia, ib, _, f, _) in pairs
                      if f == flag and ia in d and ib in d])
        res[(m, flag)] = v
        if not len(v):
            row.append('   —')
            continue
        row.append('%5.1f / %5.1f / %5.1f%%' % (v.min(), np.percentile(v, 10),
                                                100.0 * (v < 20).mean()))
    print('%-12s | %-30s | %-30s' % (m, row[0], row[1]))

print()
print('=== 第一轮「分不开」的那几对，逐口径看角度 ===')
hard = [(23, 27), (23, 25), (59, 64), (47, 51), (10, 21), (47, 48)]
print('%-12s' % '对' + ''.join('%13s' % m for m in MODES))
for (ia, ib) in hard:
    cells = []
    for m in MODES:
        d = FP[m]
        cells.append('%12.1f°' % ang(d[ia], d[ib]) if ia in d and ib in d else '          —')
    print('%-12s' % ('#%d/#%d' % (ia, ib)) + ''.join(cells))

print()
print('=== 严格判据下，同队角度最小的 6 对（逐口径）===')
same = [(ia, ib, dm, n) for (ia, ib, dm, f, n) in pairs if f]
same.sort(key=lambda p: ang(FP['strip_ab'][p[0]], FP['strip_ab'][p[1]])
          if p[0] in FP['strip_ab'] and p[1] in FP['strip_ab'] else 999)
print('%-14s %8s %8s' % ('对', '距离m', '共存帧') + ''.join('%13s' % m for m in MODES))
for (ia, ib, dm, n) in same[:6]:
    cells = []
    for m in MODES:
        d = FP[m]
        cells.append('%12.1f°' % ang(d[ia], d[ib]) if ia in d and ib in d else '          —')
    print('%-14s %8.1f %8d' % ('#%d/#%d' % (ia, ib), dm, n) + ''.join(cells))
    print('    %s  y中位 %.1f / %.1f  框高 %s' % (
        '远半场' if ymed[ia] >= NET else '近半场', ymed[ia], ymed[ib],
        [int((e['bbox'][3] - e['bbox'][1]) * VH)
         for e in ([trk[ia][len(trk[ia]) // 2][1], trk[ib][len(trk[ib]) // 2][1]])
         if e.get('bbox')]))
