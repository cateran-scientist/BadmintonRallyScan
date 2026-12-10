# 只读实验：单目贴地机位下「竖直运动 vs 地面纵深运动」的简并定量分析。
#
# 回答的问题：只拿到图像轨迹 C（函数 A 的透视投影），能不能滤出地面轨迹 B？
#   1. 从标定恢复相机高度 H、俯角 θ、焦距 f（像素）；
#   2. 验证恒等式  Ŷ = Cy + (Y−Cy)·H/(H−z)  —— 把「假设 z=0 的地面反投影」的误差写成显式式子；
#   3. 验证同一像素的两种解释之比 = (Y−Cy)/(H−z)；
#   4. 算 MMSE 单帧分配权重 w_Y（把一行像素变化归给「纵深」的最优比例）；
#   5. 算尺度探针（躯干长/框高）的理论信噪比，解释方案三为什么必然失败。
#
# 不改 index.html / app_server.py，不碰 8766。
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
sys.path.insert(0, str(ROOT))

VID_W, VID_H = 1920.0, 1080.0

st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
KEY = [k for k in st if 'annot.mp4' in k][0]
LN = {l['type']: l for l in st[KEY]['court']['lines']}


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


def proj(X, Y, Z):
    v = P @ np.array([X, Y, Z, 1.0])
    return v[0] / v[2], v[1] / v[2]


def to_ground(nx, ny):
    v = Hginv @ np.array([nx, ny, 1.0])
    return (v[0] / v[2], v[1] / v[2])


# ---------- 1. 相机内参/外参 ----------
C = np.linalg.svd(P)[2][-1]
C = C[:3] / C[3]                      # 相机中心（世界坐标，米）
H = C[2]
# 光轴方向：过主点 (0.5, 0.5) 的射线
d = np.linalg.svd(P[:, :3])[2][-1]    # P 的右零空间近似 = 光轴方向（差一个符号）
d = d if d[1] > 0 else -d             # 朝 +Y 看
pitch = math.degrees(math.asin(-d[2] / np.linalg.norm(d)))
# 焦距（像素）：地面点竖直 1 m 的像素数与理论 f(H-z)/D² 对齐
nx, ny = proj(3.05, 6.70, 0.0)
a0 = np.array(proj(3.05, 6.70, 0.0)); a1 = np.array(proj(3.05, 6.70, 1.0))
ppm = math.hypot((a1[0] - a0[0]) * VID_W, (a1[1] - a0[1]) * VID_H)
D = math.hypot(3.05 - C[0], 6.70 - C[1], H)
f_px = ppm * D * D / H

print('=== 1. 相机几何（由标定反解）===')
print('相机中心 C = (%.2f, %.2f, %.2f) m   → 相机高度 H = %.3f m' % (C[0], C[1], C[2], H))
print('光轴俯角 θ = %.2f°' % pitch)
print('等效焦距 f ≈ %.0f px（原片 1920 口径）→ 水平视场 ≈ %.1f°'
      % (f_px, 2 * math.degrees(math.atan(VID_W / 2 / f_px))))
print('网前中点 (3.05, 6.70) 竖直 1 m = %.1f px，D = %.2f m' % (ppm, D))

# ---------- 2. 恒等式验证 ----------
print('\n=== 2. 验证 Ŷ = Cy + (Y−Cy)·H/(H−z) ===')
print('%-22s %10s %10s %10s %10s' % ('(X, Y, z)', '反投影Ŷ', '公式预测', '差', '放大倍数'))
for (X, Y, z) in ((3.05, 3.0, 0.10), (3.05, 6.70, 0.10), (3.05, 12.6, 0.10),
                  (3.05, 12.6, 0.30), (0.5, 12.6, 0.10), (5.6, 12.6, 0.10)):
    nx, ny = proj(X, Y, z)
    Xh, Yh = to_ground(nx, ny)
    pred = C[1] + (Y - C[1]) * H / (H - z)
    print('(%4.2f,%5.2f,%4.2f)   %10.3f %10.3f %10.4f %10.2f'
          % (X, Y, z, Yh, pred, Yh - pred, (Yh - C[1]) / (Y - C[1])))

# ---------- 3. 同一像素的两种解释 ----------
print('\n=== 3. 同一像素变化 δv 的两种解释（远/近）===')
print('%-14s %8s %8s %8s %10s %10s %10s'
      % ('地面点', 'dv/dY', 'dv/dz', 'D', '1px=ΔY', '1px=Δz', 'ΔY/Δz'))
for (X, Y) in ((3.05, 3.0), (3.05, 6.70), (3.05, 12.6)):
    z = 0.0
    eps = 1e-4
    p0 = np.array(proj(X, Y, z)); pY = np.array(proj(X, Y + eps, z)); pZ = np.array(proj(X, Y, z + eps))
    dvY = (pY[1] - p0[1]) * VID_H / eps
    dvZ = (pZ[1] - p0[1]) * VID_H / eps
    dY1 = 1.0 / abs(dvY)
    dz1 = 1.0 / abs(dvZ)
    Dp = math.hypot(X - C[0], Y - C[1], H - z)
    print('(%4.2f,%5.2f)  %8.3f %8.3f %8.2f %9.4fm %9.4fm %9.2f'
          % (X, Y, dvY, dvZ, Dp, dY1, dz1, dY1 / dz1))
print('理论比值 (Y−Cy)/(H−z)：', end=' ')
for (X, Y) in ((3.05, 3.0), (3.05, 6.70), (3.05, 12.6)):
    print('%.2f' % ((Y - C[1]) / H), end='  ')
print()

# ---------- 4. MMSE 单帧分配权重 ----------
print('\n=== 4. 最优单帧分配：把一行像素变化归给「纵深」的比例 w_Y ===')
print('w_Y = σY²(H−z)² / (σY²(H−z)² + σz²(Y−Cy)²)')
print('%-14s' % '地面点' + ''.join('%12s' % ('σz=%.0fcm' % (s * 100)) for s in (0.01, 0.03, 0.05, 0.10)))
for sY in (0.05,):
    print('σY=%.0f cm/帧' % (sY * 100))
    for (X, Y) in ((3.05, 3.0), (3.05, 6.70), (3.05, 9.5), (3.05, 12.6)):
        row = '%-14s' % ('(%4.2f,%5.2f)' % (X, Y))
        for sz in (0.01, 0.03, 0.05, 0.10):
            num = (sY * H) ** 2
            den = num + (sz * (Y - C[1])) ** 2
            row += '%11.1f%%' % (100 * num / den)
        print(row)

# ---------- 5. 尺度探针的理论信噪比 ----------
print('\n=== 5. 尺度探针（躯干长/框高）理论信噪比 ===')
print('尺度相对变化 = ΔY/D·(D/Y 近似) → 用 ΔY/(Y−Cy) 估；实测尺度噪声中位 0.91%')
for (X, Y) in ((3.05, 3.0), (3.05, 6.70), (3.05, 12.6)):
    for dYm in (0.05, 0.20, 0.50):
        rel = dYm / (Y - C[1])
        print('  地面(%4.2f,%5.2f) 纵深步 %.2f m → 尺度变化 %.3f%%  SNR(σ=0.91%%) = %.2f'
              % (X, Y, dYm, rel * 100, rel / 0.0091))

# ---------- 6. 对数深度坐标下的噪声 ----------
print('\n=== 6. 对数深度坐标：z 噪声变成与距离无关的加性噪声 ===')
print('ln Ŷ = ln(Y−Cy) − ln(1 − z/H)   →  σ_ln = σz/(H−z)')
for sz in (0.01, 0.03, 0.05, 0.10):
    print('  σz = %.0f cm  →  σ_ln = %.4f（对全场任何距离都一样）' % (sz * 100, sz / H))
print('\n  信号（相对运动）σ_ln,signal = σY/(Y−Cy)：')
for (X, Y) in ((3.05, 3.0), (3.05, 6.70), (3.05, 12.6)):
    print('    (%4.2f,%5.2f)  σY=5cm → %.4f   卡尔曼增益 K = P/(P+R) = %.1f%%（σz=3cm）'
          % (X, Y, 0.05 / (Y - C[1]),
             100 * ((0.05 / (Y - C[1])) ** 2) / (((0.05 / (Y - C[1])) ** 2) + (0.03 / H) ** 2)))
