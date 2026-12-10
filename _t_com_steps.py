# 只读实验：用「步数」+「步长先验」给重心基准高度 Z0 定区间，并数出真实步数。
#
# 为什么不用直线度：3D 直线经相机投影仍是直线，地面轨迹在任何 Z0 下都是直线，
#   偏离量只反映噪声，且 Z0 越大轨迹被压得越小 → 判据单调退化（_t_com_z0.py 已证伪）。
# 能用的量：走过的地面距离。标注 A 段「走 6 步」⇒ 距离 ≈ 步数 × 步长。
#   成人走步步长约 0.55~0.85 m（文献常用 0.6~0.8 m）。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
ZA = 0.08
CONF = 0.2
VID_W, VID_H = 1920.0, 1080.0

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
                        'knL': (kp[13][0], kp[13][1]), 'knR': (kp[14][0], kp[14][1]),
                        'foot': (e['ix'], e['iy'])})
    return out


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


def foot_strikes(S, key, fps=30.0):
    """数落脚次数：踝在图像上的速度出现「明显停顿」的次数。
    用图像空间（与尺度无关）：先平滑，再找速度的局部低谷。"""
    v = np.array([[d[key][0] * VID_W, d[key][1] * VID_H] for d in S])
    k = np.ones(3) / 3.0
    vs = np.stack([np.convolve(v[:, i], k, mode='same') for i in range(2)], axis=1)
    sp = np.linalg.norm(np.diff(vs, axis=0), axis=1) * fps      # px/s
    med = np.median(sp)
    thr = 0.35 * med
    hits, i = [], 1
    while i < len(sp) - 1:
        if sp[i] < thr and sp[i] <= sp[i - 1] and sp[i] <= sp[i + 1]:
            hits.append(i)
            i += 4
        else:
            i += 1
    return hits, sp


S = seg(1, 15.04, 18.60)
print('=== A 段：#1，%s ~ %s，%d 帧（标注：走 6 步，几乎直线）===' %
      (fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))
dur = S[-1]['t'] - S[0]['t']
print('  时长 %.2f s；标注 6 步 ⇒ 步频 %.2f 步/秒（成人走步常见 1.6~2.0）'
      % (dur, 6.0 / dur))

for key, nm in (('anL', '左踝'), ('anR', '右踝')):
    hits, sp = foot_strikes(S, key)
    print('  %s：图像速度中位 %.0f px/s；检出 %d 次停顿（落脚）→ %s'
          % (nm, np.median(sp), len(hits),
             ', '.join(fmt(S[h]['t']) for h in hits)))

print('\n  走过的地面距离 vs 假设的髋高 Z0（髋中点按恒定高度投到地面）：')
print('    %-8s %10s %14s %14s' % ('Z0(m)', '距离(m)', '6 步时步长', '5 步时步长'))
hm = np.array([d['hipM'] for d in S])
for Z0 in np.arange(0.30, 1.31, 0.10):
    G = np.array([at_z(p[0], p[1], Z0) for p in hm])
    dist = float(np.linalg.norm(G[-1] - G[0]))
    print('    %-8.2f %10.2f %14.2f %14.2f' % (Z0, dist, dist / 6, dist / 5))

print('\n  对照：v3 脚点首尾直线距离 %.2f m；两踝中点 %.2f m'
      % (np.linalg.norm(at_z(*S[-1]['foot'], 0.0) - at_z(*S[0]['foot'], 0.0)),
         np.linalg.norm((at_z(*S[-1]['anL'], ZA) + at_z(*S[-1]['anR'], ZA)) / 2
                        - (at_z(*S[0]['anL'], ZA) + at_z(*S[0]['anR'], ZA)) / 2)))
print('  → 步长 0.55~0.85 m 对应的 Z0 区间，可从上表读出。')
