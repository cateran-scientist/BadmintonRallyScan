# 只读：把用户给的三段真实标注落到 ylp640_320 的带号检测上，核对并测量。
#
# 标注（用户 2026-12-07 口述）：
#   A. 0:15.04 ~ 0:18.60  近区 #1  走 6 步，几乎直线
#   B. 1:34.27            近区 #37 蹬跨步 1 步
#   C. 1:29.10            近区 #29 向后双脚起跳 1 步
#
# 追踪号来自 _t_real_tracks.js（按 index.html 的 trackRows 原样复刻）。
# 相机 P 由 app_state.json 的球场标定反解（与 _t_torso_gate.py 同一套）。
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0

# ---------------- 标定 → 单应 / 相机 ----------------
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
Hginv = np.linalg.inv(Hg)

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
C = np.linalg.solve(P[:, :3], -P[:, 3])       # 相机中心（世界米制）


def proj(X, Y, z):
    v = P @ np.array([X, Y, z, 1.0])
    return v[0] / v[2], v[1] / v[2]


def ray_at_z(nx, ny, z):
    """图像点 (nx,ny) 的视线与水平面 z 的交点（世界米制）。"""
    a = P @ np.array([0.0, 0.0, 0.0, 1.0])
    b = P @ np.array([0.0, 0.0, 1.0, 1.0])
    # 视线方向：P 的第 3 列（z 方向）在图像上的投影给出无穷远点；
    # 直接用相机中心 + 图像点反解：世界点 = C + s * d，d 由 P 的零空间给出。
    M = P[:, :3]
    d = np.linalg.solve(M, np.array([nx, ny, 1.0]) * 0 + np.array([nx, ny, 1.0]))
    # d = M^{-1} [nx,ny,1] 方向（齐次），归一化使 z 分量为 1
    if abs(d[2]) < 1e-12:
        return None
    d = d / d[2]
    s = (z - C[2]) / d[2] * d[2]
    return C + s * d


# ---------------- 载入带号检测 ----------------
VAR = 'ylp640_256'      # 用户页面上看的变体（#37 / #29 只在这个变体里存在）
TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']
CONF = 0.2

KP = {'nose': 0, 'eyeL': 1, 'eyeR': 2, 'earL': 3, 'earR': 4,
      'shL': 5, 'shR': 6, 'elL': 7, 'elR': 8, 'wrL': 9, 'wrR': 10,
      'hipL': 11, 'hipR': 12, 'knL': 13, 'knR': 14, 'anL': 15, 'anR': 16}


def mid(kp, ids):
    pts = [kp[i] for i in ids if kp[i][2] >= CONF]
    if len(pts) < len(ids):
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def seg(tid, t0, t1):
    out = []
    for row in ROWS:
        if not (t0 - 1e-6 <= row['t'] <= t1 + 1e-6):
            continue
        for e in row['dets']:
            if e['id'] != tid:
                continue
            kp = e['kpts']
            b = e['bbox']
            d = {'t': row['t'], 'bbox': b, 'kpts': kp,
                 'hip': mid(kp, (11, 12)), 'sh': mid(kp, (5, 6)),
                 'anL': mid(kp, (15,)), 'anR': mid(kp, (16,)),
                 'knL': mid(kp, (13,)), 'knR': mid(kp, (14,)),
                 'foot': (e['ix'], e['iy'])}
            out.append(d)
    return out


def fmt(t):
    m = int(t // 60)
    return '%d:%05.2f' % (m, t - 60 * m)


SEGS = (('A 走 6 步', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))

print('相机中心 C = (%.2f, %.2f, %.2f) m' % (C[0], C[1], C[2]))
print('数据：%d 帧，t=%s ~ %s' % (len(ROWS), fmt(ROWS[0]['t']), fmt(ROWS[-1]['t'])))

for name, tid, t0, t1 in SEGS:
    print('\n=== %s：追踪号 #%d，%s ~ %s ===' % (name, tid, fmt(t0), fmt(t1)))
    s = seg(tid, t0, t1)
    if not s:
        # 看看这个时间窗里有哪些号
        ids = {}
        for row in ROWS:
            if t0 - 0.5 <= row['t'] <= t1 + 0.5:
                for e in row['dets']:
                    ids[e['id']] = ids.get(e['id'], 0) + 1
        print('  ★ 该时间窗里没有 #%d。附近出现的追踪号：%s'
              % (tid, ', '.join('#%d(%d帧)' % kv for kv in sorted(ids.items()))))
        continue
    print('  命中 %d 帧（%s ~ %s）' % (len(s), fmt(s[0]['t']), fmt(s[-1]['t'])))
    ok = lambda k: sum(1 for d in s if d[k] is not None)
    print('  关键点可用帧数：髋中点 %d / 肩中点 %d / 左踝 %d / 右踝 %d / 左膝 %d / 右膝 %d'
          % (ok('hip'), ok('sh'), ok('anL'), ok('anR'), ok('knL'), ok('knR')))
    # 脚点地面读数（v3 现状）
    gs = [ray_at_z(*d['foot'], 0.0) for d in s]
    gs = [g for g in gs if g is not None]
    if gs:
        G = np.array(gs)
        print('  v3 脚点地面读数：X %.2f~%.2f m，Y %.2f~%.2f m'
              % (G[:, 0].min(), G[:, 0].max(), G[:, 1].min(), G[:, 1].max()))
        if len(G) > 2:
            # 直线度：拟合直线后的残差
            c = G.mean(axis=0)
            u, sv, vt = np.linalg.svd(G - c)
            d = (G - c) @ vt[0]
            r = (G - c) @ vt[1]
            print('  直线拟合：主方向 (%.2f, %.2f)，沿主方向走 %.2f m，偏离直线 中位 %.3f m / 最大 %.3f m'
                  % (vt[0][0], vt[0][1], d.max() - d.min(),
                     np.median(np.abs(r)), np.abs(r).max()))
    # 髋中点图像轨迹
    hp = [d['hip'] for d in s if d['hip'] is not None]
    if hp:
        H = np.array(hp)
        print('  髋中点图像（640 口径）：x %.1f~%.1f，y %.1f~%.1f'
              % (H[:, 0].min() * 640, H[:, 0].max() * 640,
                 H[:, 1].min() * 360, H[:, 1].max() * 360))
