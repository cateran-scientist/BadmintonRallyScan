# 只读实验：不固定髋高，用骨架链（踩地踝 → 膝 → 髋）逐帧解髋高，再拟合重心函数。
#
# 数据：_t_real_tracks_ylp640_256.json（按 index.html 的 trackRows 原样复刻的带号检测）
# 标注（用户 2026-12-07）：
#   A. 0:15.04~0:18.60  #1  走 6 步，几乎直线
#   B. 1:33.80~1:34.80  #37 蹬跨步 1 步（用户给的是 1:34.27 那一刻）
#   C. 1:28.60~1:29.60  #29 向后双脚起跳 1 步（用户给的是 1:29.10 那一刻）
#
# 原理：
#   踩地脚的踝关节高度 z_a 已知（取 0.08 m）⇒ 它的地面位置 A 是**绝对锚点**（无歧义）。
#   小腿长 Ls（踝→膝）、大腿长 Lt（膝→髋）是刚体常数。
#   膝的图像点给一条视线，|K − A| = Ls ⇒ K 有两个解（视线与球面的交点）。
#   髋的图像点给一条视线，|H − K| = Lt ⇒ 髋高 Z_h 有两个解。
#   两条腿各给一组候选；用「时间上总变化最小」挑出一条平滑序列（这就是「拟合重心的函数」）。
#   (Ls, Lt) 用网格扫描，按「两条腿给出的一致程度」打分。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_256'
ZA = 0.08            # 踝关节离地高度（m）
CONF = 0.2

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


def sphere_s(nx, ny, ctr, R):
    """视线与球面 |X − ctr| = R 的交点参数 s（X = C + s·d），返回 [s1, s2] 或 []。"""
    d = ray(nx, ny)
    e = C - ctr
    a = d @ d
    b = 2.0 * (e @ d)
    c = e @ e - R * R
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    sq = math.sqrt(disc)
    return [(-b - sq) / (2 * a), (-b + sq) / (2 * a)]


# ---------------- 数据 ----------------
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
            g = lambda i: (kp[i][0], kp[i][1]) if kp[i][2] >= CONF else None
            hm = (kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2
            out.append({'t': row['t'], 'hipM': hm, 'hipL': g(11), 'hipR': g(12),
                        'knL': g(13), 'knR': g(14), 'anL': g(15), 'anR': g(16),
                        'shM': ((kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2),
                        'foot': (e['ix'], e['iy'])})
    return out


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


def chain_candidates(d, Ls, Lt):
    """返回 [(Z_h, 腿, K点)]：两条腿各自沿 踝(地面) → 膝 → 髋 解出的髋高候选。"""
    res = []
    for leg, an, kn, hp in (('L', d['anL'], d['knL'], d['hipL']),
                            ('R', d['anR'], d['knR'], d['hipR'])):
        if not (an and kn and hp):
            continue
        A = at_z(an[0], an[1], ZA)
        for sk in sphere_s(kn[0], kn[1], A, Ls):
            if sk <= 0:
                continue
            K = C + sk * ray(kn[0], kn[1])
            for sh in sphere_s(hp[0], hp[1], K, Lt):
                if sh <= 0:
                    continue
                Zh = C[2] + sh * ray(hp[0], hp[1])[2]
                if 0.35 <= Zh <= 1.45:
                    res.append((Zh, leg, K))
    return res


def dp_smooth(cands_per_frame):
    """每帧一组候选值，挑一条使 Σ|Z_t − Z_{t−1}| 最小的序列（总变化最小）。"""
    if not cands_per_frame:
        return []
    n = len(cands_per_frame)
    best = [None] * n
    # 初始化：每帧候选到「该帧候选中位数」的距离
    for i, cs in enumerate(cands_per_frame):
        if not cs:
            best[i] = []
            continue
        zs = sorted(c[0] for c in cs)
        med = zs[len(zs) // 2]
        best[i] = [(c[0], abs(c[0] - med), None) for c in cs]
    for i in range(1, n):
        prev = best[i - 1]
        for j, (z, c0, _) in enumerate(best[i]):
            if not prev:
                best[i][j] = (z, c0, None)
                continue
            bp = min(prev, key=lambda p: p[1] + abs(z - p[0]))
            best[i][j] = (z, c0 + bp[1] + abs(z - bp[0]), bp)
    # 回溯
    last = [i for i in range(n) if best[i]]
    if not last:
        return [None] * n
    i = last[-1]
    j = min(range(len(best[i])), key=lambda k: best[i][k][1])
    out = [None] * n
    while i >= 0:
        if best[i]:
            out[i] = cands_per_frame[i][j]
            prev = best[i][j][2]
            if prev is None:
                i -= 1
                # 往前找最近的有候选的帧
                while i >= 0 and not best[i]:
                    i -= 1
                if i >= 0:
                    j = min(range(len(best[i])), key=lambda k: best[i][k][1])
                continue
            i -= 1
            while i >= 0 and not best[i]:
                i -= 1
            if i >= 0:
                j = prev[2] if False else min(range(len(best[i])),
                                              key=lambda k: best[i][k][1])
        else:
            i -= 1
    return out


def cross_leg_agreement(cands_per_frame):
    """两条腿候选之间的最小差（m），取全段中位。双脚支撑时应当接近 0。"""
    ds = []
    for cs in cands_per_frame:
        zl = [c[0] for c in cs if c[1] == 'L']
        zr = [c[0] for c in cs if c[1] == 'R']
        if zl and zr:
            ds.append(min(abs(a - b) for a in zl for b in zr))
    return (float(np.median(ds)), len(ds)) if ds else (float('nan'), 0)


SEGS = (('A 走 6 步', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))

print('相机中心 C = (%.2f, %.2f, %.2f) m；踝高 z_a = %.2f m；变体 %s'
      % (C[0], C[1], C[2], ZA, VAR))

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n=== %s：#%d，%s ~ %s，%d 帧 ===' % (name, tid, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))

    # ---- 网格扫描 (Ls, Lt) ----
    rows = []
    for Ls in np.arange(0.34, 0.56, 0.02):
        for Lt in np.arange(0.34, 0.56, 0.02):
            cp = [chain_candidates(d, Ls, Lt) for d in S]
            nfr = sum(1 for c in cp if c)
            if nfr < len(S) * 0.5:
                continue
            med, n = cross_leg_agreement(cp)
            rows.append((med, Ls, Lt, nfr, n))
    rows.sort()
    print('  (Ls, Lt) 网格：可行组合 %d 个；两腿一致性最好的 5 个：' % len(rows))
    for med, Ls, Lt, nfr, n in rows[:5]:
        print('    Ls=%.2f Lt=%.2f  两腿髋高差中位 %.3f m（%d 帧有双腿候选，%d/%d 帧有解）'
              % (Ls, Lt, med, n, nfr, len(S)))

    if not rows:
        print('  ★ 没有可行组合')
        continue
    med, Ls, Lt, nfr, n = rows[0]
    print('  选定 Ls=%.2f m，Lt=%.2f m（腿长合计 %.2f m）' % (Ls, Lt, Ls + Lt))

    cp = [chain_candidates(d, Ls, Lt) for d in S]
    # 每帧取「两腿候选中最接近中位」的那个，作为髋高初值
    Zh = []
    for cs in cp:
        if not cs:
            Zh.append(None)
            continue
        zs = sorted(c[0] for c in cs)
        m = zs[len(zs) // 2]
        Zh.append(min(cs, key=lambda c: abs(c[0] - m))[0])
    zz = [z for z in Zh if z is not None]
    print('  髋高：可用 %d/%d 帧，中位 %.3f m，p10 %.3f，p90 %.3f，帧间变化中位 %.3f m'
          % (len(zz), len(S), np.median(zz), np.percentile(zz, 10), np.percentile(zz, 90),
             np.median([abs(b - a) for a, b in zip(zz, zz[1:])])))

    # ---- 重心垂心：用解出的髋高，把髋中点投到地面 ----
    G = []
    for d, z in zip(S, Zh):
        if z is None:
            G.append(None)
            continue
        G.append(at_z(d['hipM'][0], d['hipM'][1], z))
    Gv = np.array([g for g in G if g is not None])
    Gf = np.array([at_z(*d['foot'], 0.0) for d in S])
    for tag, arr in (('重心垂心（骨架链解髋高）', Gv), ('v3 脚点（现状）', Gf)):
        c = arr.mean(axis=0)
        u, sv, vt = np.linalg.svd(arr - c)
        dd = (arr - c) @ vt[0]
        r = (arr - c) @ vt[1]
        print('  %-22s X %.2f~%.2f，Y %.2f~%.2f；走 %.2f m，偏离直线 中位 %.3f / 最大 %.3f m'
              % (tag, arr[:, 0].min(), arr[:, 0].max(), arr[:, 1].min(), arr[:, 1].max(),
                 dd.max() - dd.min(), np.median(np.abs(r)), np.abs(r).max()))
