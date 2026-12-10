# 只读实验：时间维平滑能把速度噪声压到多少？会不会把真实移动压掉？
#
# 背景：_t_still_speed.py 量出「人真的没动时」单帧地面速度噪声
#   v3 脚点中位 0.66 / p90 2.35 m/s；髋中点 1.37 / 4.66 m/s（比 v3 更差）。
#   发球/死球判据吃的是速度，且不需要单帧精度（0.3 s 分辨率够用）⇒ 试时间维平滑。
#
# 两个问题：
#   Q1 平滑后静止时的假速度降到多少？
#   Q2 平滑会不会把真实移动压掉？—— 用 A 段（用户标注走 6 步，步长实测平均 0.556 m、
#      锚点链主方向跨度 3.104 m / 3.43 s ⇒ 真实平均速度约 0.90 m/s）检验。
#
# 口径说明（重要）：
#   静止窗口判据用髋中点图像残差，会「偏向挑髋噪声小的帧」，对髋不公平。
#   所以这里补一个**与髋无关**的静止判据：人形框中心（bbox）的图像残差。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_256'
CONF = 0.2
FPS = 30.0
ZH_REF = 0.82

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


TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

seq = {}
for row in ROWS:
    t = row['t']
    for e in row['dets']:
        kp = e['kpts']
        if kp[11][2] < CONF or kp[12][2] < CONF:
            continue
        bb = e.get('bbox')
        bc = None
        if bb and len(bb) >= 4:
            bc = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
        seq.setdefault(e['id'], []).append({
            't': t, 'foot': (e['ix'], e['iy']),
            'hip': ((kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2),
            'bc': bc,
        })
for k in seq:
    seq[k].sort(key=lambda d: d['t'])

W = 8
STILL_PX = 6.0


def still_mask(s, key):
    """按 key（'hip' 或 'bc'）的图像残差判定静止窗。"""
    n = len(s)
    ok = np.zeros(n, bool)
    for i in range(n):
        a, b = max(0, i - W), min(n, i + W + 1)
        if b - a < 2 * W + 1:
            continue
        seg_ = s[a:b]
        ts = np.array([d['t'] for d in seg_])
        if ts[-1] - ts[0] > (2 * W + 2) / FPS:
            continue
        if any(d[key] is None for d in seg_):
            continue
        hx = np.array([d[key][0] for d in seg_]) * VID_W
        hy = np.array([d[key][1] for d in seg_]) * VID_H
        A = np.vstack([np.ones(len(ts)), ts - ts.mean()]).T
        rx = hx - A @ np.linalg.lstsq(A, hx, rcond=None)[0]
        ry = hy - A @ np.linalg.lstsq(A, hy, rcond=None)[0]
        if max(np.ptp(rx), np.ptp(ry)) < STILL_PX:
            ok[i] = True
    return ok


# ---------------- 平滑方案 ----------------
def smooth_series(s, key, win, mode):
    """对图像坐标做时间平滑（只对连续帧）。mode: 'med' 中值 / 'mean' 均值。"""
    n = len(s)
    px = np.array([d[key][0] for d in s])
    py = np.array([d[key][1] for d in s])
    ts = np.array([d['t'] for d in s])
    ox, oy = np.zeros(n), np.zeros(n)
    h = win // 2
    for i in range(n):
        a, b = max(0, i - h), min(n, i + h + 1)
        idx = [j for j in range(a, b) if abs(ts[j] - ts[i]) <= (h + 1) / FPS]
        if not idx:
            ox[i], oy[i] = px[i], py[i]
            continue
        if mode == 'med':
            ox[i], oy[i] = np.median(px[idx]), np.median(py[idx])
        else:
            ox[i], oy[i] = px[idx].mean(), py[idx].mean()
    return ox, oy


def speed_after_smooth(s, key, z, win, mode, span):
    """先时间平滑图像坐标，再换算地面，再隔 span 帧求速度（m/s）。返回 [(帧下标, 速度)]。"""
    ox, oy = smooth_series(s, key, win, mode)
    out = []
    for i in range(span, len(s)):
        a, b = s[i - span], s[i]
        if b['t'] - a['t'] > (span + 1.5) / FPS:
            continue
        ga = at_z(ox[i - span], oy[i - span], z)
        gb = at_z(ox[i], oy[i], z)
        out.append((i, math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / (b['t'] - a['t'])))
    return out


def still_speed(s, ok, key, z, win, mode, span):
    return [v for i, v in speed_after_smooth(s, key, z, win, mode, span)
            if ok[i] and ok[i - span]]


print('=== §1 两种静止判据（髋 vs 人形框中心），单帧 v3 脚点假速度 ===')
print('  %-22s %8s %8s %8s %10s' % ('静止判据', '帧对数', '中位', 'p90', '>2m/s'))
for nm, key in (('髋中点残差', 'hip'), ('人形框中心残差', 'bc')):
    vals = []
    for k, s in seq.items():
        ok = still_mask(s, key)
        for i in range(1, len(s)):
            if not (ok[i] and ok[i - 1]):
                continue
            a, b = s[i - 1], s[i]
            if b['t'] - a['t'] > 1.5 / FPS:
                continue
            ga, gb = at_z(a['foot'][0], a['foot'][1], 0.0), at_z(b['foot'][0], b['foot'][1], 0.0)
            vals.append(math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / (b['t'] - a['t']))
    if vals:
        over = sum(1 for x in vals if x > 2.0)
        print('  %-22s %8d %8.2f %8.2f %9.1f%%'
              % (nm, len(vals), q(vals, .5), q(vals, .9), 100.0 * over / len(vals)))

print('\n=== §2 时间平滑能把假速度压到多少（静止判据 = 人形框中心，与髋无关） ===')
print('  %-34s %8s %8s %8s %10s' % ('方案', '帧对数', '中位', 'p90', '>2m/s'))
CFG = (
    ('v3 脚点，单帧（现状）', 'foot', 0.0, 1, 'mean', 1),
    ('v3 脚点，平滑 5 帧中值', 'foot', 0.0, 5, 'med', 3),
    ('v3 脚点，平滑 9 帧中值', 'foot', 0.0, 9, 'med', 5),
    ('v3 脚点，平滑 15 帧中值', 'foot', 0.0, 15, 'med', 8),
    ('髋中点，单帧', 'hip', ZH_REF, 1, 'mean', 1),
    ('髋中点，平滑 5 帧中值', 'hip', ZH_REF, 5, 'med', 3),
    ('髋中点，平滑 9 帧中值', 'hip', ZH_REF, 9, 'med', 5),
    ('髋中点，平滑 15 帧中值', 'hip', ZH_REF, 15, 'med', 8),
)
res = {}
for nm, key, z, win, mode, span in CFG:
    vals = []
    for k, s in seq.items():
        if key == 'foot' or all(d[key] is not None for d in s):
            ok = still_mask(s, 'bc')
            vals += still_speed(s, ok, key, z, win, mode, span)
    res[nm] = vals
    if vals:
        over = sum(1 for x in vals if x > 2.0)
        print('  %-34s %8d %8.2f %8.2f %9.1f%%'
              % (nm, len(vals), q(vals, .5), q(vals, .9), 100.0 * over / len(vals)))

# ---------------- §3 平滑会不会压掉真实移动 ----------------
# A 段：#1，15.04~18.60 走 6 步；锚点链主方向跨度 3.104 m / 3.43 s ⇒ 真实平均约 0.90 m/s
print('\n=== §3 平滑会不会压掉真实移动（A 段 #1 走 6 步，真值 ≈ 0.90 m/s） ===')
A = [d for d in seq.get(1, []) if 15.04 - 1e-6 <= d['t'] <= 18.60 + 1e-6]
print('  A 段帧数 %d' % len(A))
if len(A) > 20:
    print('  %-34s %10s %10s %10s' % ('方案', '首尾位移m', '平均速度', '与真值差'))
    for nm, key, z, win, mode, span in CFG:
        ox, oy = smooth_series(A, key, win, mode)
        g0 = at_z(ox[0], oy[0], z)
        g1 = at_z(ox[-1], oy[-1], z)
        d = math.hypot(g1[0] - g0[0], g1[1] - g0[1])
        dur = A[-1]['t'] - A[0]['t']
        print('  %-34s %10.3f %10.3f %+10.3f'
              % (nm, d, d / dur, d / dur - 0.90))
