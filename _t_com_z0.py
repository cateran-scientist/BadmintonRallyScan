# 只读实验：用用户标注「几乎直线」当检验量，扫描重心基准高度 Z0。
#
# 动机：_t_com_fit.py 发现骨架链能解稳髋高的**变化**（帧间 1.2 cm），
#       但解不住**绝对值**（腿长未知，三段解出 0.70~0.90 m）。
#       绝对值差 10 cm → 近区纵深误差约 0.45 m。
#       所以把髋高写成 Z_h(t) = Z0 + δ(t)：δ(t) 由骨架链给，Z0 用标注来定。
#
# 检验量（A 段「走 6 步，几乎直线」）：
#   髋中点投到地面后偏离拟合直线多少。Z0 选错 → 地面轨迹被拉弯 → 偏离变大。
#   扫描 Z0 看最优点有多尖，就知道这个量能不能定住 Z0。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
ZA = 0.08
CONF = 0.2

st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
KEY = [k for k in st if 'annot.mp4' in k][0]
_len = lambda l: math.hypot(l['p2'][0] - l['p1'][0], l['p2'][1] - l['p1'][1])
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


def at_z(nx, ny, z):
    d = np.linalg.solve(M3, np.array([nx, ny, 1.0]))
    return C + (z - C[2]) / d[2] * d


TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']


def seg(tid, t0, t1):
    out = []
    for row in ROWS:
        if not (t0 - 1e-6 <= row['t'] <= t1 + 1e-6):
            continue
        for e in row['dets']:
            if e['id'] != tid:
                continue
            kp = e['kpts']
            out.append({'t': row['t'],
                        'hipM': ((kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2),
                        'anL': (kp[15][0], kp[15][1]), 'anR': (kp[16][0], kp[16][1]),
                        'foot': (e['ix'], e['iy'])})
    return out


def straight(arr):
    c = arr.mean(axis=0)
    u, sv, vt = np.linalg.svd(arr - c)
    r = (arr - c) @ vt[1]
    d = (arr - c) @ vt[0]
    return float(np.median(np.abs(r))), float(np.abs(r).max()), float(d.max() - d.min())


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


SEGS = (('A 走 6 步（标注：几乎直线）', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))

print('相机中心 C = (%.2f, %.2f, %.2f) m；变体 %s' % (C[0], C[1], C[2], VAR))

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n=== %s：#%d，%s ~ %s，%d 帧 ==='
          % (name, tid, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))
    hm = np.array([d['hipM'] for d in S])
    print('  Z0 扫描（髋中点按恒定高度投到地面，看偏离直线多少）：')
    print('    %-8s %10s %10s %10s' % ('Z0(m)', '偏离中位', '偏离最大', '走过距离'))
    best = None
    for Z0 in np.arange(0.40, 1.41, 0.05):
        G = np.array([at_z(p[0], p[1], Z0) for p in hm])
        med, mx, dist = straight(G)
        if best is None or med < best[0]:
            best = (med, Z0)
        if abs(Z0 * 100 % 10) < 1e-6:
            print('    %-8.2f %10.3f %10.3f %10.3f' % (Z0, med, mx, dist))
    print('  → 最优 Z0 = %.2f m，偏离中位 %.3f m' % (best[1], best[0]))
    # 对照
    Gf = np.array([at_z(*d['foot'], 0.0) for d in S])
    med, mx, dist = straight(Gf)
    print('  对照 v3 脚点（现状）：偏离中位 %.3f m / 最大 %.3f m / 走 %.2f m' % (med, mx, dist))
    Ga = np.array([(at_z(*d['anL'], ZA) + at_z(*d['anR'], ZA)) / 2 for d in S])
    med, mx, dist = straight(Ga)
    print('  对照 两踝中点（假设都在地面）：偏离中位 %.3f m / 最大 %.3f m / 走 %.2f m'
          % (med, mx, dist))

    # 步数：左右踝地面读数交替静止的次数
    def steps(key):
        g = np.array([at_z(*d[key], ZA) for d in S])
        v = np.linalg.norm(np.diff(g, axis=0), axis=1)
        still = v < 0.02
        runs = []
        n = 0
        for s in still:
            if s:
                n += 1
            else:
                if n >= 3:
                    runs.append(n)
                n = 0
        if n >= 3:
            runs.append(n)
        return len(runs)
    print('  静止段计数（踝地面读数帧间位移 <2 cm 且持续 ≥3 帧）：左 %d 次，右 %d 次'
          % (steps('anL'), steps('anR')))
