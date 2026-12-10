# 只读实验：色度竖线能不能在「位置分不开」的地方把人分开？
#
# 背景（用户 2026-12-07）：速度是目的，但速度要先有轨迹，轨迹要靠位置判断「谁是谁」。
#   若色度能不依赖位置判断谁是谁，位置精度就不重要了。
#   任务书 §19.4 已测出整框色度竖线：同人 10.2°/p90 20.4°、异人 36.8°/p10 25.3°，
#   阈值 24° 时 94%/94%；但 §20.4 判「用不上」—— 当时只用它做「断轨后补配」，而用户不要墓碑。
#   本脚本测一个当时没测的用法：**色度能不能在位置盲区里当关联依据**。
#
# 三个问题：
#   Q1 位置盲区（同帧两人地面距离 < 0.5 m，正是位置关联会换号的地方）里，
#      色度角还分得开吗？—— 分不开就说明色度救不了这里。
#   Q2 对照：同帧两人距离 > 2 m（位置本来就能分开）时色度角是多少。
#   Q3 纯色度关联的可行性：按 §19.4 的 6% 错分率，一条 100 帧轨迹能撑多久。
#
# 数据：_t_real_tracks_ylp640_256.json（页面 trackRows 原样复刻，追踪号与页面一致）
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
import cv2                                    # noqa: E402

VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_256'
NB = 16
TRIM = 0.12

# ---------------- 相机（与 _t_com_fit.py 同口径） ----------------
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
bl, br = inter(LN['net'], LN['post_l']), inter(LN['net'], LN['post_r'])
tr_, tl_ = inter(LN['net_band'], LN['post_r']), inter(LN['net_band'], LN['post_l'])
Hn = homography([[0, 0], [CW, 0], [CW, 1.55], [0, 1.55]], [bl, br, tr_, tl_])


def camera_from_planes(Hg, Hn):
    col = lambda H, i: np.array([H[0][i], H[1][i], H[2][i]])
    g1, g2, g3 = col(Hg, 0), col(Hg, 1), col(Hg, 2)
    n1, n2, n3 = col(Hn, 0), col(Hn, 1), col(Hn, 2)
    target = 6.70 * g2 + g3
    den = n1 @ n1 + n3 @ n3
    s = (n1 @ g1 + n3 @ target) / den
    p3 = s * n2
    return np.array([[g1[0], g2[0], p3[0], g3[0]],
                     [g1[1], g2[1], p3[1], g3[1]],
                     [g1[2], g2[2], p3[2], g3[2]]])


P = camera_from_planes(Hg, Hn)
M3 = P[:, :3]
C = np.linalg.solve(M3, -P[:, 3])


def ray(nx, ny):
    return np.linalg.solve(M3, np.array([nx, ny, 1.0]))


def at_z(nx, ny, z):
    d = ray(nx, ny)
    return C + (z - C[2]) / d[2] * d


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


def q(v, p):
    return float(np.percentile(v, p * 100)) if len(v) else float('nan')


# ---------------- 色度竖线（与 _t_chroma6.py::strip 同口径） ----------------
def strip(lab, x0, x1, y0, y1, n=NB, trim=TRIM):
    x0 = max(0, int(round(x0))); x1 = min(int(VID_W) - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(int(VID_H) - 1, int(round(y1)))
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


def ang(v1, v2):
    if v1 is None or v2 is None:
        return None
    c = float(np.dot(v1, v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


# ---------------- 载入带号检测 ----------------
TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

by_t = {}
for row in ROWS:
    by_t.setdefault(round(row['t'], 3), []).append(row)

# 每帧每人的地面位置（脚点按 z=0 换算，与追踪器一致）+ 框
frame_dets = {}
for row in ROWS:
    t = round(row['t'], 3)
    lst = []
    for e in row['dets']:
        bb = e.get('bbox')
        if not bb or len(bb) < 4:
            continue
        g = at_z(e['ix'], e['iy'], 0.0)
        if not all(map(math.isfinite, g[:2])):
            continue
        if abs(g[0]) > 20 or g[1] < -15 or g[1] > 30:
            continue
        lst.append({'id': e['id'], 'g': (g[0], g[1]), 'bbox': bb,
                    'score': e.get('score', float('nan'))})
    frame_dets[t] = lst

# ---------------- 挑样本 ----------------
NEAR = 0.5      # 位置盲区：地面距离 < 0.5 m
FAR = 2.0       # 对照：> 2 m
MAX_FRAMES = 260

near_pairs, far_pairs = [], []
for t, lst in frame_dets.items():
    if len(lst) < 2:
        continue
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            a, b = lst[i], lst[j]
            d = math.hypot(a['g'][0] - b['g'][0], a['g'][1] - b['g'][1])
            if d < NEAR:
                near_pairs.append((t, a, b, d))
            elif d > FAR:
                far_pairs.append((t, a, b, d))

rng = np.random.default_rng(7)


def pick(pairs, cap):
    if len(pairs) <= cap:
        return pairs
    idx = rng.choice(len(pairs), size=cap, replace=False)
    return [pairs[i] for i in sorted(idx)]


near_sel = pick(near_pairs, MAX_FRAMES)
far_sel = pick(far_pairs, MAX_FRAMES)
want = sorted({p[0] for p in near_sel} | {p[0] for p in far_sel})
print('同帧两人地面距离 < %.1f m 的对：%d 个（抽 %d）' % (NEAR, len(near_pairs), len(near_sel)))
print('同帧两人地面距离 > %.1f m 的对：%d 个（抽 %d）' % (FAR, len(far_pairs), len(far_sel)))
print('需要解码 %d 帧' % len(want))

# ---------------- 解码取色 ----------------
store = {}
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
want_set = set(want)
n = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    t = round(n / fps, 3)
    n += 1
    if t > max(want) + 0.1:
        break
    if t not in want_set:
        continue
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    for d in frame_dets.get(t, []):
        bb = d['bbox']
        s = strip(lab, bb[0] * VID_W, bb[2] * VID_W, bb[1] * VID_H, bb[3] * VID_H)
        if s is not None:
            store[(t, d['id'])] = s
cap.release()
print('取到色度指纹 %d 个' % len(store))


def pair_ang(t, a, b):
    return ang(store.get((t, a['id'])), store.get((t, b['id'])))


# ---------------- Q1 / Q2 ----------------
near_ang, near_ovl = [], []
for (t, a, b, d) in near_sel:
    r = pair_ang(t, a, b)
    if r is None:
        continue
    near_ang.append(r)
    # 两人框的水平重叠比例（色度被污染的直接原因）
    ax0, ax1 = a['bbox'][0], a['bbox'][2]
    bx0, bx1 = b['bbox'][0], b['bbox'][2]
    inter_ = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ovl = inter_ / max(1e-6, min(ax1 - ax0, bx1 - bx0))
    near_ovl.append(ovl)

far_ang = [r for r in (pair_ang(t, a, b) for (t, a, b, d) in far_sel) if r is not None]

THR = 24.0
print('\n=== Q1/Q2 异人同帧的色度角（整框竖线） ===')
print('  %-30s %6s %8s %8s %8s %10s' % ('场景', '样本', '中位', 'p10', 'p25', '>24°占比'))
for nm, v in (('位置盲区：地面距离 < 0.5 m', near_ang),
              ('对照：地面距离 > 2 m', far_ang)):
    if not v:
        continue
    over = sum(1 for x in v if x > THR)
    print('  %-30s %6d %8.1f %8.1f %8.1f %9.1f%%'
          % (nm, len(v), q(v, .5), q(v, .1), q(v, .25), 100.0 * over / len(v)))
print('  参考：同一人跨帧（§19.4）中位 10.2°、p90 20.4°')

if near_ovl:
    print('\n  盲区里两人框的水平重叠比例：中位 %.2f，p90 %.2f'
          % (q(near_ovl, .5), q(near_ovl, .9)))
    hi = [a for a, o in zip(near_ang, near_ovl) if o > 0.3]
    lo = [a for a, o in zip(near_ang, near_ovl) if o <= 0.3]
    for nm, v in (('框重叠 > 30%', hi), ('框重叠 ≤ 30%', lo)):
        if v:
            over = sum(1 for x in v if x > THR)
            print('    %-16s 样本 %4d  中位 %6.1f°  p10 %6.1f°  >24° 占 %5.1f%%'
                  % (nm, len(v), q(v, .5), q(v, .1), 100.0 * over / len(v)))

# ---------------- Q3 纯色度关联能撑多久 ----------------
print('\n=== Q3 纯色度关联（完全不用位置）能撑多久 ===')
print('  按 §19.4：阈值 24° 时同人过 94% / 异人拒 94% ⇒ 每帧误关联率约 6%')
for L in (10, 30, 60, 100, 300):
    print('    一条 %3d 帧的轨迹，全程不换号的概率 ≈ %.4f%%' % (L, 100.0 * (0.94 ** L)))
print('  ⇒ 纯色度关联在 30 fps 下撑不过 1 秒，必须与位置结合。')

# ---------------- Q4 353/354 那例 ----------------
print('\n=== Q4 353→354 换号那例（t=11.767→11.800），色度认得出是同一人吗 ===')
T353, T354 = round(11.767, 3), round(11.800, 3)
a_ = {d['id']: d for d in frame_dets.get(T353, [])}
b_ = {d['id']: d for d in frame_dets.get(T354, [])}
print('  353 帧的 ID：%s' % sorted(a_))
print('  354 帧的 ID：%s' % sorted(b_))
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    t = round(n / fps, 3)
    n += 1
    if t > 11.9:
        break
    if t not in (T353, T354):
        continue
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    for d in frame_dets.get(t, []):
        bb = d['bbox']
        s = strip(lab, bb[0] * VID_W, bb[2] * VID_W, bb[1] * VID_H, bb[3] * VID_H)
        if s is not None:
            store[(t, d['id'])] = s
cap.release()
print('  353 帧各 ID 指纹两两夹角：')
ids = sorted(a_)
for i in range(len(ids)):
    for j in range(i + 1, len(ids)):
        r = ang(store.get((T353, ids[i])), store.get((T353, ids[j])))
        print('    #%d vs #%d：%s' % (ids[i], ids[j], '%.1f°' % r if r is not None else 'n/a'))
print('  353→354 跨帧（全部组合，找最小角 = 色度认为最像同一人的那一对）：')
best = []
for i in ids:
    for j in sorted(b_):
        r = ang(store.get((T353, i)), store.get((T354, j)))
        if r is not None:
            best.append((r, i, j))
best.sort()
for r, i, j in best[:6]:
    print('    353 #%-3d → 354 #%-3d：%5.1f°' % (i, j, r))
