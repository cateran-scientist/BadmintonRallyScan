# 只读实验：色度能不能救「脚点跳变撞硬门」导致的换号？
#
# 上一步的发现（_t_chroma_blind.py）：
#   · 同帧两人地面距离 < 0.5 m 的对 **0 个** ⇒ 换号不是「两人挨得近」
#   · 353→354 换号那例色度认得出：#8→#11 只有 27.1°，而 #8 在 353 帧里跟别人都 57~70°
#   · 但 27.1° 略高于 §19.4 定的 24° 阈值 ⇒ 按绝对阈值会被拒掉
#
# 本脚本：找出全片所有「一个 ID 消失 + 另一个 ID 出现，且地面位置差在 0.3~1.2 m」
#   的事件（= 脚点跳变撞 0.4 m 硬门被切开），看色度角分布，以及「按最小角配对」能否救回。
#
# 数据：_t_real_tracks_ylp640_256.json（页面 trackRows 原样复刻）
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
MAX_EVENTS = 150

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


TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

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
        lst.append({'id': e['id'], 'g': (g[0], g[1]), 'bbox': bb})
    frame_dets[t] = lst

times = sorted(frame_dets)
tset = {t: {d['id'] for d in frame_dets[t]} for t in times}

# ---------------- 找「消失 + 出现」事件 ----------------
# 某 ID 在 t 帧还在、t+1 帧没了；另一个 ID 在 t 帧没有、t+1 帧有了；
# 两者地面位置差在 0.3~1.2 m（脚点跳变撞 0.4 m 硬门的典型范围）
events = []
for k in range(len(times) - 1):
    ta, tb = times[k], times[k + 1]
    if tb - ta > 1.5 / 30.0:
        continue
    gone = tset[ta] - tset[tb]
    born = tset[tb] - tset[ta]
    if not gone or not born:
        continue
    ga = {d['id']: d for d in frame_dets[ta]}
    gb = {d['id']: d for d in frame_dets[tb]}
    for i in gone:
        for j in born:
            d = math.hypot(ga[i]['g'][0] - gb[j]['g'][0], ga[i]['g'][1] - gb[j]['g'][1])
            if 0.3 <= d <= 1.2:
                events.append((ta, tb, i, j, d))

print('「一消一现 + 地面距离 0.3~1.2 m」事件：%d 个' % len(events))
if not events:
    print('（没有事件，无法评估）')
    raise SystemExit

# 统计全片 ID 生命周期
life = {}
for t in times:
    for i in tset[t]:
        life[i] = life.get(i, 0) + 1
print('追踪号 %d 个' % len(life))
print('其中寿命 ≤3 帧的短命号 %d 个' % sum(1 for v in life.values() if v <= 3))

rng = np.random.default_rng(7)
sel = events if len(events) <= MAX_EVENTS else [events[i] for i in
                                                sorted(rng.choice(len(events), MAX_EVENTS, replace=False))]
want = sorted({e[0] for e in sel} | {e[1] for e in sel})
print('抽 %d 个事件，需解码 %d 帧' % (len(sel), len(want)))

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

# ---------------- 评估 ----------------
own, best_other, rank_ok = [], [], 0
n_eval = 0
for (ta, tb, i, j, d) in sel:
    va, vb = store.get((ta, i)), store.get((tb, j))
    if va is None or vb is None:
        continue
    n_eval += 1
    r = ang(va, vb)
    own.append(r)
    # 同一对帧里，#i 在 ta 帧的指纹 vs tb 帧所有「新生 ID」的指纹
    cands = []
    for jj in (tset[tb] - tset[ta]):
        v = store.get((tb, jj))
        if v is not None:
            cands.append((ang(va, v), jj))
    # 也和 tb 帧里「一直存在的 ID」比（它们不是候选，但要能区分开）
    for jj in (tset[tb] & tset[ta]):
        v = store.get((tb, jj))
        if v is not None and jj != i:
            cands.append((ang(va, v), jj))
    if cands:
        cands.sort()
        best_other.append(cands[0][0])
        if cands[0][1] == j:
            rank_ok += 1

print('\n=== 色度对「消失 ID → 出现 ID」这对候选的判别 ===')
print('  样本 %d 个事件' % n_eval)
print('  %-34s %8s %8s %8s %8s' % ('', '中位', 'p10', 'p25', 'p90'))
print('  %-34s %8.1f %8.1f %8.1f %8.1f'
      % ('本对（消失 ID vs 出现 ID）', q(own, .5), q(own, .1), q(own, .25), q(own, .9)))
if best_other:
    print('  %-34s %8.1f %8.1f %8.1f %8.1f'
          % ('同帧最像的另一个', q(best_other, .5), q(best_other, .1),
             q(best_other, .25), q(best_other, .9)))
print('  参考：同一人跨帧（§19.4）中位 10.2°、p90 20.4°；异人同帧 36.8°、p10 25.3°')

print('\n=== 按阈值判定（把本对当成「同一人」）===')
print('  %-10s %14s %14s' % ('阈值', '本对判为同人', '本对判为异人'))
for thr in (24, 28, 32, 36, 40):
    ok = sum(1 for x in own if x <= thr)
    print('  %-10s %13.1f%% %13.1f%%' % (thr, 100.0 * ok / len(own), 100.0 * (len(own) - ok) / len(own)))

if best_other:
    print('\n=== 「最小角配对」是否选中正确的那一对 ===')
    print('  选中正确 ID：%d / %d（%.1f%%）'
          % (rank_ok, n_eval, 100.0 * rank_ok / max(1, n_eval)))
    print('  （候选 = 该帧所有新生 ID + 一直存在的其他 ID）')

print('\n=== 前 12 个事件的明细 ===')
print('  %-8s %-8s %-8s %-8s %9s %9s' % ('消失', '出现', '距离m', '色度角', '最像另一', '最小角ID'))
for (ta, tb, i, j, d) in sel[:12]:
    va, vb = store.get((ta, i)), store.get((tb, j))
    r = ang(va, vb)
    cands = []
    for jj in (tset[tb] - tset[ta]) | (tset[tb] & tset[ta]):
        if jj == i:
            continue
        v = store.get((tb, jj))
        if v is not None:
            cands.append((ang(va, v), jj))
    cands.sort()
    print('  %-8s #%-7d #%-7d %9.3f %9s %9s %9s'
          % (fmt(ta), i, j, d, '%.1f°' % r if r is not None else 'n/a',
             '%.1f°' % cands[0][0] if cands else 'n/a',
             '#%d' % cands[0][1] if cands else '-'))
