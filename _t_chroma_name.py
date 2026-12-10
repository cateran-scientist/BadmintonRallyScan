# -*- coding: utf-8 -*-
"""色度能不能当「姓名」（身份持久化）—— 严格判据版。

用户 2026-12-07 问：能不能用色度标记球员姓名，下场后再上也不换姓名。
这比 §40/§41 的「相邻帧重连」更进一步 —— 那里 gap 只有 1 帧，这里 gap 可以是
几十秒（下场、喝水、换边）。位置关联在这种情况下完全无能为力，只有外观可用。

★ 严格判据（不依赖人标「谁是谁」）：
  【必为不同人】两条轨迹在**同一帧**里同时出现，且地面距离 > 2.0 m。
      （一个人不可能同时站在相距 2 m 的两处；短命碎片与主轨迹虽然也「共存」，
        但它们地面距离很近，是同一人的换号残留 —— 第一版判据就栽在这里。）
  【可能同一人】两条轨迹时间完全不重叠。
  ⇒ 判据：若色度能当姓名，则「必为不同人」的角度必须**全部很大**；
          且「不共存对」的角度分布应明显偏向小角度（真同一人）。

数据：_t_real_tracks_ylp640_256.json（页面 trackRows 原样复刻，relink 关，66 个号）
取色口径与 _t_chroma_blind.py / _t_chroma6.py 相同：肩→髋躯干带，竖向 16 行
(a,b) 均值，L2 归一化。指纹缓存到 sig/chroma_name_<变体>.npz。
只读，不写任何状态。
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import cv2

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
NB = 16
TRIM = 0.12
KP_SHO = (5, 6)
KP_HIP = (11, 12)
PER_TRACK = 24
MIN_CONF = 0.30
FAR_M = 2.0
CACHE = ROOT / 'sig' / ('chroma_name_%s.npz' % VAR)


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


# ---------------- 相机（与 _t_chroma_blind.py 同口径） ----------------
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
Hg = homography([[0, 0], [CW, 0], [CW, CL], [0, CL]], [nBL, nBR, fBR, fBL])
# ★ homography(src=球场, dst=图像) 算出来的是「球场 → 图像」；
#   脚点换算要的是反方向，必须求逆（第一版漏了这步，三个人全被映射到同一点）。
Hg_inv = np.linalg.inv(Hg)


def ground(nx, ny):
    """图像归一化坐标 → 地面米制（z=0 平面单应）。"""
    v = Hg_inv @ np.array([nx, ny, 1.0])
    if abs(v[2]) < 1e-12:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def strip(lab, x0, x1, y0, y1, n=NB, trim=TRIM):
    x0 = max(0, int(round(x0))); x1 = min(int(VW) - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(int(VH) - 1, int(round(y1)))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    mx = int(round((x1 - x0) * trim))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, 1:3].astype(np.float32)
    prof = sub.mean(axis=1) - 128.0
    yi = np.linspace(0, prof.shape[0] - 1, n)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, prof.shape[0] - 1)
    fr = (yi - lo)[:, None]
    v = (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32).reshape(-1)
    nrm = float(np.linalg.norm(v))
    return (v / nrm).astype(np.float32) if nrm > 1e-6 else None


def torso_band(e):
    kp = e.get('kpts') or []
    if len(kp) >= 17:
        sh = [kp[i] for i in KP_SHO if kp[i][2] >= MIN_CONF]
        hp = [kp[i] for i in KP_HIP if kp[i][2] >= MIN_CONF]
        if sh and hp:
            x0 = min(p[0] for p in sh) * VW; x1 = max(p[0] for p in sh) * VW
            y0 = float(np.mean([p[1] for p in sh])) * VH
            y1 = float(np.mean([p[1] for p in hp])) * VH
            cx, hw = (x0 + x1) / 2, (x1 - x0) / 2 * 0.75
            return [cx - hw, cx + hw, y0, y1]
    bb = e.get('bbox')
    if bb and len(bb) >= 4:
        x0, y0, x1, y1 = bb[0] * VW, bb[1] * VH, bb[2] * VW, bb[3] * VH
        cx, hw = (x0 + x1) / 2, (x1 - x0) / 2 * 0.75
        return [cx - hw, cx + hw, y0 + 0.18 * (y1 - y0), y0 + 0.52 * (y1 - y0)]
    return None


def ang(v1, v2):
    c = float(np.dot(v1, v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------- 载入 ----------------
TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

trk = {}          # id -> [(t, band, ground)]
for r in ROWS:
    t = r['t']
    for e in r['dets']:
        band = torso_band(e)
        g = ground(e['ix'], e['iy'])
        if band is None or g is None:
            continue
        if not all(map(math.isfinite, g)) or abs(g[0]) > 20 or g[1] < -15 or g[1] > 30:
            continue
        trk.setdefault(e['id'], []).append((t, band, g))

ids = sorted(trk)
print('轨迹数 %d' % len(ids))

# 每帧每人的地面位置
frame_g = {}
for i in ids:
    for (t, _, g) in trk[i]:
        frame_g.setdefault(round(t, 3), []).append((i, g))

# ---------------- 指纹（带缓存） ----------------
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    fp = {int(k): v for k, v in zip(z['ids'], z['fps'])}
    print('指纹读缓存 %d 条' % len(fp))
else:
    want = {}
    for i in ids:
        lst = trk[i]
        if len(lst) > PER_TRACK:
            idx = np.linspace(0, len(lst) - 1, PER_TRACK).round().astype(int)
            lst = [lst[j] for j in sorted(set(idx.tolist()))]
        for (t, band, _) in lst:
            want.setdefault(round(t, 3), []).append((i, band))
    want_t = sorted(want)
    print('需要解码 %d 帧' % len(want_t))
    store = {}
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    want_set = set(want_t)
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = round(n / fps, 3)
        n += 1
        if t > want_t[-1] + 0.1:
            break
        if t not in want_set:
            continue
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        for (i, band) in want[t]:
            s = strip(lab, band[0], band[1], band[2], band[3])
            if s is not None:
                store.setdefault(i, []).append(s)
    cap.release()
    fp = {}
    for i, lst in store.items():
        m = np.median(np.stack(lst), axis=0)
        nrm = float(np.linalg.norm(m))
        if nrm > 1e-6:
            fp[i] = (m / nrm).astype(np.float32)
    np.savez(CACHE, ids=np.array(sorted(fp)), fps=np.stack([fp[i] for i in sorted(fp)]))
    print('指纹算完 %d 条，已缓存' % len(fp))

span = {}
for i in ids:
    ts = [t for (t, _, _) in trk[i]]
    span[i] = (min(ts), max(ts), len(ts))


# ---------------- 判据 A：同帧且地面距离 > 2 m ⇒ 必为不同人 ----------------
def coexist_far(a, b):
    """返回 (是否共存过远, 最常见距离的中位)"""
    ds = []
    for t, lst in frame_g.items():
        ga = [g for (i, g) in lst if i == a]
        gb = [g for (i, g) in lst if i == b]
        if ga and gb:
            ds.append(min(math.hypot(x[0] - y[0], x[1] - y[1]) for x in ga for y in gb))
    if not ds:
        return False, None
    return (np.median(ds) > FAR_M), float(np.median(ds))


diff, near_co = [], []
for a in range(len(ids)):
    for b in range(a + 1, len(ids)):
        ia, ib = ids[a], ids[b]
        if ia not in fp or ib not in fp:
            continue
        far, dm = coexist_far(ia, ib)
        if dm is None:
            continue
        A = ang(fp[ia], fp[ib])
        (diff if far else near_co).append((A, ia, ib, dm))

diff.sort(); near_co.sort()
print()
print('=== A 同帧共存且地面距离中位 > %.1f m ⇒ 必为不同人：n=%d ===' % (FAR_M, len(diff)))
v = np.array([x[0] for x in diff])
print('  角度  min %.1f  p10 %.1f  中位 %.1f  p90 %.1f  max %.1f'
      % (v.min(), np.percentile(v, 10), np.median(v), np.percentile(v, 90), v.max()))
print('  ★ 小于 20° 的对：%d 个（%.1f%%）  小于 25°：%d 个  小于 30°：%d 个'
      % ((v < 20).sum(), 100.0 * (v < 20).mean(), (v < 25).sum(), (v < 30).sum()))
print('  角度最小的 15 对（这些是色度分不开的真·不同人）：')
for (A, ia, ib, dm) in diff[:15]:
    print('    %5.1f°  #%d[%s-%s n=%d] vs #%d[%s-%s n=%d]  同帧距离 %.1f m'
          % (A, ia, fmt(span[ia][0]), fmt(span[ia][1]), span[ia][2],
             ib, fmt(span[ib][0]), fmt(span[ib][1]), span[ib][2], dm))

print()
print('=== B 同帧共存但地面距离 ≤ %.1f m（多为同一人换号残留）：n=%d ===' % (FAR_M, len(near_co)))
if near_co:
    v2 = np.array([x[0] for x in near_co])
    print('  角度  min %.1f  p10 %.1f  中位 %.1f  p90 %.1f'
          % (v2.min(), np.percentile(v2, 10), np.median(v2), np.percentile(v2, 90)))
    print('  小于 20°：%d 个（%.1f%%）' % ((v2 < 20).sum(), 100.0 * (v2 < 20).mean()))

# ---------------- 判据 C：时间完全不重叠 ----------------
def overlap(a, b):
    return min(span[a][1], span[b][1]) >= max(span[a][0], span[b][0])


dis = []
for a in range(len(ids)):
    for b in range(a + 1, len(ids)):
        ia, ib = ids[a], ids[b]
        if ia not in fp or ib not in fp or overlap(ia, ib):
            continue
        dis.append((ang(fp[ia], fp[ib]), ia, ib))
dis.sort()
print()
print('=== C 时间不重叠（可能同一人）n=%d ===' % len(dis))
v3 = np.array([x[0] for x in dis])
h, edges = np.histogram(v3, bins=[0, 10, 20, 30, 40, 50, 60, 90, 181])
for k in range(len(h)):
    print('    %3d°–%3d° : %d' % (edges[k], edges[k + 1], h[k]))
print('  最小的 12 对：')
for (A, ia, ib) in dis[:12]:
    print('    %5.1f°  #%d[%s-%s n=%d] vs #%d[%s-%s n=%d]'
          % (A, ia, fmt(span[ia][0]), fmt(span[ia][1]), span[ia][2],
             ib, fmt(span[ib][0]), fmt(span[ib][1]), span[ib][2]))

# ---------------- 判据 D：能不能只靠色度把 4 个人分开？ ----------------
# 用「必为不同人」的约束做一致性检查：任何聚类方案都不能把 diff 里的对放进同一类。
print()
print('=== D 只靠色度聚类，会不会把「必为不同人」并到一起？ ===')
good = [i for i in ids if i in fp]
for TH in (15, 20, 25, 30, 35):
    par = {i: i for i in good}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for a in range(len(good)):
        for b in range(a + 1, len(good)):
            if ang(fp[good[a]], fp[good[b]]) < TH:
                ra, rb = find(good[a]), find(good[b])
                if ra != rb:
                    par[ra] = rb
    cls = {}
    for i in good:
        cls.setdefault(find(i), []).append(i)
    # 统计被错误合并的「必为不同人」对
    bad = 0
    for (A, ia, ib, dm) in diff:
        if find(ia) == find(ib):
            bad += 1
    print('  阈值 %2d° → %2d 类；把「必为不同人」错并的对：%d / %d（%.1f%%）'
          % (TH, len(cls), bad, len(diff), 100.0 * bad / max(1, len(diff))))
