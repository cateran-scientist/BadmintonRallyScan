# -*- coding: utf-8 -*-
"""色度当「姓名」第二问：同队两人穿同色球衣，色度分得开吗？

第一轮（_t_chroma_name.py）结论：66 条轨迹里「必为不同人」的 163 对中，
有 6 对色度角 < 20°（最小 5.5°），**全部是同队两人**（同半场）。
⇒ 只用躯干带 (a,b) 分不开同队 —— 而「下场后再上」最需要分开的正是同队两人。

本脚本测 6 种取色口径，看哪种能把同队两人分开：
  1. torso_ab   躯干带 (a,b)            ← 第一轮用的
  2. torso_lab  躯干带 (L,a,b)          加明度：球衣深浅
  3. full_ab    头→脚全身竖线 (a,b)     短裤/鞋/发色进来
  4. full_lab   头→脚全身竖线 (L,a,b)
  5. legs_ab    髋→脚 (a,b)             短裤颜色
  6. head_ab    头→肩 (a,b)             发色/肤色
  7. combo      torso_lab ⊕ legs_ab ⊕ head_ab 拼接

判据同第一轮：同帧共存且地面距离 > 2 m ⇒ 必为不同人。
★ 重点看「同半场（=同队）的必为不同人对」的最小角与 <20° 比例。
只读，缓存到 sig/chroma_name2_<变体>.npz。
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
CACHE = ROOT / 'sig' / ('chroma_name2_%s.npz' % VAR)

MODES = ['torso_ab', 'torso_lab', 'full_ab', 'full_lab', 'legs_ab', 'head_ab', 'combo']


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# ---------------- 相机 ----------------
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


def prof_of(lab, x0, x1, y0, y1, chans, n=NB, trim=TRIM):
    """竖向 n 行、指定通道的均值向量（未归一化）。"""
    x0 = max(0, int(round(x0))); x1 = min(int(VW) - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(int(VH) - 1, int(round(y1)))
    if x1 - x0 < 4 or y1 - y0 < 6:
        return None
    mx = int(round((x1 - x0) * trim))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, chans].astype(np.float32)
    p = sub.mean(axis=1)
    yi = np.linspace(0, p.shape[0] - 1, n)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, p.shape[0] - 1)
    fr = (yi - lo)[:, None]
    v = (p[lo] * (1 - fr) + p[hi] * fr).astype(np.float32)
    if 0 in chans:                       # L 通道去均值，只留相对明暗
        v[:, 0] -= v[:, 0].mean()
    else:
        v = v - 128.0
    return v.reshape(-1)


def nrm(v):
    if v is None:
        return None
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def bands_of(e):
    """返回 {部位: [x0,x1,y0,y1]}；关键点缺失时用 bbox 兜底。"""
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) >= 17:
        sh = [kp[i] for i in (5, 6) if kp[i][2] >= MIN_CONF]
        hp = [kp[i] for i in (11, 12) if kp[i][2] >= MIN_CONF]
        an = [kp[i] for i in (15, 16) if kp[i][2] >= MIN_CONF]
        if sh and hp:
            x0 = min(p[0] for p in sh) * VW; x1 = max(p[0] for p in sh) * VW
            cx, hw = (x0 + x1) / 2, (x1 - x0) / 2 * 0.75
            ys = float(np.mean([p[1] for p in sh])) * VH
            yh = float(np.mean([p[1] for p in hp])) * VH
            ya = (float(np.mean([p[1] for p in an])) * VH) if an else yh + (yh - ys) * 1.6
            top = bb[1] * VH if bb else ys - (yh - ys) * 1.0
            return {
                'head': [cx - hw, cx + hw, top, ys],
                'torso': [cx - hw, cx + hw, ys, yh],
                'legs': [cx - hw, cx + hw, yh, ya],
                'full': [cx - hw, cx + hw, top, ya],
            }
    if bb and len(bb) >= 4:
        x0, y0, x1, y1 = bb[0] * VW, bb[1] * VH, bb[2] * VW, bb[3] * VH
        cx, hw = (x0 + x1) / 2, (x1 - x0) / 2 * 0.75
        h = y1 - y0
        return {
            'head': [cx - hw, cx + hw, y0, y0 + 0.18 * h],
            'torso': [cx - hw, cx + hw, y0 + 0.18 * h, y0 + 0.52 * h],
            'legs': [cx - hw, cx + hw, y0 + 0.52 * h, y1],
            'full': [cx - hw, cx + hw, y0, y1],
        }
    return None


def fingerprint(lab, bands, mode):
    if bands is None:
        return None
    if mode == 'torso_ab':
        return nrm(prof_of(lab, *bands['torso'], chans=(1, 2)))
    if mode == 'torso_lab':
        return nrm(prof_of(lab, *bands['torso'], chans=(0, 1, 2)))
    if mode == 'full_ab':
        return nrm(prof_of(lab, *bands['full'], chans=(1, 2)))
    if mode == 'full_lab':
        return nrm(prof_of(lab, *bands['full'], chans=(0, 1, 2)))
    if mode == 'legs_ab':
        return nrm(prof_of(lab, *bands['legs'], chans=(1, 2)))
    if mode == 'head_ab':
        return nrm(prof_of(lab, *bands['head'], chans=(1, 2)))
    if mode == 'combo':
        parts = []
        for part, ch in (('torso', (0, 1, 2)), ('legs', (1, 2)), ('head', (1, 2))):
            v = nrm(prof_of(lab, *bands[part], chans=ch))
            if v is None:
                return None
            parts.append(v / math.sqrt(3.0))
        return nrm(np.concatenate(parts))
    return None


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
        b = bands_of(e)
        g = ground(e['ix'], e['iy'])
        if b is None or g is None:
            continue
        if not all(map(math.isfinite, g)) or abs(g[0]) > 20 or g[1] < -15 or g[1] > 30:
            continue
        trk.setdefault(e['id'], []).append((t, b, g))

ids = sorted(trk)
frame_g = {}
for i in ids:
    for (t, _, g) in trk[i]:
        frame_g.setdefault(round(t, 3), []).append((i, g))

span = {}
ymed = {}
for i in ids:
    ts = [t for (t, _, _) in trk[i]]
    span[i] = (min(ts), max(ts), len(ts))
    ymed[i] = float(np.median([g[1] for (_, _, g) in trk[i]]))

# ---------------- 指纹 ----------------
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
        for (t, b, _) in lst:
            want.setdefault(round(t, 3), []).append((i, b))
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
        for (i, b) in want[t]:
            for m in MODES:
                f = fingerprint(lab, b, m)
                if f is not None:
                    store[m].setdefault(i, []).append(f)
    cap.release()
    FP = {}
    for m in MODES:
        d = {}
        for i, lst in store[m].items():
            v = np.median(np.stack(lst), axis=0)
            nn = float(np.linalg.norm(v))
            if nn > 1e-6:
                d[i] = (v / nn).astype(np.float32)
        FP[m] = d
    np.savez(CACHE, ids=np.array(sorted(FP[MODES[0]])),
             **{m: np.stack([FP[m][i] for i in sorted(FP[m])]) for m in MODES})
    print('指纹算完并缓存')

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
        if dm > FAR_M:
            pairs.append((ia, ib, dm, same_half(ia, ib)))

print('必为不同人对 %d 个（同队 %d / 跨队 %d）'
      % (len(pairs), sum(1 for p in pairs if p[3]), sum(1 for p in pairs if not p[3])))
print()
print('%-11s | %-28s | %-28s' % ('口径', '同队（最关键）', '跨队'))
print('%-11s | %-28s | %-28s' % ('', 'min / p10 / <20°占比', 'min / p10 / <20°占比'))
print('-' * 74)
for m in MODES:
    d = FP[m]
    row = []
    for flag in (True, False):
        v = np.array([ang(d[ia], d[ib]) for (ia, ib, _, f) in pairs
                      if f == flag and ia in d and ib in d])
        if not len(v):
            row.append('   —')
            continue
        row.append('%5.1f / %5.1f / %5.1f%%' % (v.min(), np.percentile(v, 10),
                                                100.0 * (v < 20).mean()))
    print('%-11s | %-28s | %-28s' % (m, row[0], row[1]))

# ---------------- 同队最难的 6 对逐口径 ----------------
print()
print('=== 第一轮「同队分不开」的那几对，逐口径看角度 ===')
hard = [(23, 27), (23, 25), (59, 64), (47, 51), (10, 21), (47, 48)]
print('%-12s' % '对' + ''.join('%11s' % m[:10] for m in MODES))
for (ia, ib) in hard:
    cells = []
    for m in MODES:
        d = FP[m]
        cells.append('%10.1f°' % ang(d[ia], d[ib]) if ia in d and ib in d else '         —')
    print('%-12s' % ('#%d/#%d' % (ia, ib)) + ''.join(cells))
