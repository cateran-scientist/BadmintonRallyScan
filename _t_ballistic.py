# 只读实验：分段物理模型（蹬地 / 腾空 / 落地）拟合脚点轨迹 —— 含估计器自检。
#
# 模型：腾空段 X(τ)=X0+Vx·τ, Y(τ)=Y0+Vy·τ（水平匀速），
#       z(τ) = z0 + ½·g·τ·(T−τ)（竖直只受重力，落地回到同高度）。
# 检验量：把 g 放开拟合得 g_eff。真腾空 → ≈9.81；纯地面纵深移动 → ≈0。
#         零自由参数判据（Bieler et al. ICCV 2019；Volley3D 2026 同思路）。
#
# 计算技巧：相机射线与「离地 z 平面」的交点对 z 仿射 → 地面读数(z) = G0 + z·S。
#   于是对任意 g，模型要求 G0(τ)+dz(τ)·S(τ) 关于 τ 成直线 → 闭式线性最小二乘。
#   脚点与髋点**各自**拟合一条直线（共享 g 与 T），避免两者系统偏差互相污染。
#
# 不改 index.html / app_server.py，不碰 8766。数据只用第二步 ylp640_320。
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_320'
G0 = 9.81
GGRID = np.arange(0.0, 20.01, 0.25)

# ---------------- 标定 → 相机 ----------------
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
bl, br = inter(LN['net'], LN['post_l']), inter(LN['net'], LN['post_r'])
tr_, tl_ = inter(LN['net_band'], LN['post_r']), inter(LN['net_band'], LN['post_l'])
Hn = homography([[0, 0], [CW, 0], [CW, 1.55], [0, 1.55]], [bl, br, tr_, tl_])


def camera_from_planes(Hg, Hn):
    col = lambda H, i: np.array([H[0][i], H[1][i], H[2][i]])
    g1, g2, g3 = col(Hg, 0), col(Hg, 1), col(Hg, 2)
    n1, n2, n3 = col(Hn, 0), col(Hn, 1), col(Hn, 2)
    target = 6.70 * g2 + g3
    s = (n1 @ g1 + n3 @ target) / (n1 @ n1 + n3 @ n3)
    p3 = s * n2
    return np.array([[g1[0], g2[0], p3[0], g3[0]],
                     [g1[1], g2[1], p3[1], g3[1]],
                     [g1[2], g2[2], p3[2], g3[2]]])


P = camera_from_planes(Hg, Hn)
C = np.linalg.svd(P)[2][-1]
C = C[:3] / C[3]
H_CAM = C[2]
B0 = np.array([-P[0][3], -P[1][3], -P[2][3]])
B1 = np.array([-P[0][2], -P[1][2], -P[2][2]])


def ray_params(nx, ny):
    A = np.array([[P[0][0], P[0][1], -nx],
                  [P[1][0], P[1][1], -ny],
                  [P[2][0], P[2][1], -1.0]])
    Ai = np.linalg.inv(A)
    return (Ai @ B0)[:2], (Ai @ B1)[:2]


def proj(X, Y, z):
    v = P @ np.array([X, Y, z, 1.0])
    return v[0] / v[2], v[1] / v[2]


print('相机中心 C = (%.2f, %.2f, %.2f) m，H = %.3f m' % (C[0], C[1], C[2], H_CAM))


def q(v, p):
    v = sorted(x for x in v if x is not None and math.isfinite(x))
    return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')


def mad_std(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if len(v) < 3:
        return float('nan')
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


# ---------------- 估计器：对一个窗口扫描 g ----------------
def line_rss(M, tau):
    """M (G, L, 2) → 每个 g 的直线拟合残差平方和 (G,)。"""
    nn = len(tau)
    St, Stt = tau.sum(), (tau * tau).sum()
    den = nn * Stt - St * St
    Sv = M.sum(axis=1)
    Stv = (M * tau[None, :, None]).sum(axis=1)
    sl = (nn * Stv - St * Sv) / den
    ic = (Sv - sl * St) / nn
    return np.maximum((M * M).sum(axis=1) - ic * Sv - sl * Stv, 0.0).sum(axis=1), ic, sl


def g_scan(G0a, Sa, z0a, G0b, Sb, z0b, tau, T):
    """脚点(a)与髋点(b)各自拟合直线，共享 g。返回 dict。"""
    dz = 0.5 * GGRID[:, None] * tau[None, :] * (T - tau)[None, :]
    Ma = G0a[None] + (dz + z0a)[:, :, None] * Sa[None]
    Mb = G0b[None] + (dz + z0b)[:, :, None] * Sb[None]
    ra, ica, sla = line_rss(Ma, tau)
    rb, icb, slb = line_rss(Mb, tau)
    tot = ra + rb
    k = int(np.argmin(tot))
    ka = int(np.argmin(ra))
    kb = int(np.argmin(rb))
    n = 4 * len(tau)
    F = ((tot[0] - tot[k]) / 1.0) / max(tot[k] / max(1, n - 9), 1e-12)
    return dict(g=float(GGRID[k]), g_foot=float(GGRID[ka]), g_hip=float(GGRID[kb]),
                rms=float(math.sqrt(tot[k] / n)), rms0=float(math.sqrt(tot[0] / n)),
                rms_foot=float(math.sqrt(ra[ka] / (2 * len(tau)))),
                rms_hip=float(math.sqrt(rb[kb] / (2 * len(tau)))),
                F=float(F), ic=ica[k], sl=sla[k], icb=icb[k], slb=slb[k])


# ---------------- §1 估计器自检（合成跳跃，已知答案）----------------
print('\n=== §1 估计器自检：注入已知跳跃，看能否把 g 找回来 ===')
rng = np.random.default_rng(7)


def synth(X0, Y0, Vx, Vy, T, zc, sig_px, trials):
    """生成一段恰好覆盖一次腾空（τ ∈ [0, T]）的轨迹，加图像噪声后跑估计器。"""
    fps = 30.0
    L = int(round(T * fps)) + 1
    taus = np.arange(L) / fps
    Ta = taus[-1] - taus[0]
    res = []
    for _ in range(trials):
        G0f, Sf, G0h, Sh = [], [], [], []
        for tau in taus:
            dz = 0.5 * G0 * tau * (Ta - tau)
            X, Y = X0 + Vx * tau, Y0 + Vy * tau
            f = proj(X, Y, dz)
            h = proj(X, Y, zc + dz)
            if sig_px > 0:
                f = (f[0] + rng.normal(0, sig_px) / VID_W, f[1] + rng.normal(0, sig_px) / VID_H)
                h = (h[0] + rng.normal(0, sig_px) / VID_W, h[1] + rng.normal(0, sig_px) / VID_H)
            a, b = ray_params(*f)
            c, d_ = ray_params(*h)
            G0f.append(a); Sf.append(b); G0h.append(c); Sh.append(d_)
        G0f, Sf, G0h, Sh = map(np.array, (G0f, Sf, G0h, Sh))
        r = g_scan(G0f, Sf, 0.0, G0h, Sh, zc, taus, Ta)
        res.append((r['g'], r['F']))
    return np.array(res)


print('  零噪声自检（应精确回到 9.75/10.0）：', end=' ')
r0 = synth(3.05, 9.0, 0.3, 1.2, 0.30, 0.80, 0.0, 1)
print('g_eff = %.2f' % r0[0][0])
for (X0, Y0, T, label) in ((3.05, 9.0, 0.30, '网前 Y=9.0，T=0.30s（腾空高 0.11m）'),
                           (3.05, 12.6, 0.30, '远端 Y=12.6，T=0.30s'),
                           (3.05, 12.6, 0.20, '远端 Y=12.6，T=0.20s（腾空高 0.05m）'),
                           (3.05, 12.6, 0.13, '远端 Y=12.6，T=0.13s（腾空高 0.02m）')):
    print('\n%s' % label)
    print('  %-10s %10s %10s %10s' % ('噪声σ', 'g_eff中位', 'g_eff p10-p90', 'F中位'))
    for sig in (0.5, 1.0, 2.0, 3.0, 5.0):
        r = synth(X0, Y0, 0.3, 1.2, T, 0.80, sig, 200)
        print('  %-10s %10.2f %10s %10.1f'
              % ('%.1f px' % sig, q(r[:, 0], .5),
                 '%.1f~%.1f' % (q(r[:, 0], .1), q(r[:, 0], .9)), q(r[:, 1], .5)))

# ---------------- 数据 ----------------
d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows = d['people'][VAR]
FPS = d.get('fps') or (1.0 / (rows[1][0] - rows[0][0]))
print('\nfps = %.3f，帧数 %d，t = %.2f ~ %.2f s' % (FPS, len(rows), rows[0][0], rows[-1][0]))


def foot_v3(p):
    b, kp = p['bbox'], p['kpts']
    tx = (b[0] + b[2]) / 2
    s, n = 0.0, 0
    for i in (5, 6, 11, 12):
        if kp[i][2] >= 0.2:
            s += kp[i][0]; n += 1
    if n >= 2:
        tx = s / n
    a = 0.0
    if kp[15][2] >= 0.2 and kp[16][2] >= 0.2:
        a = abs(kp[15][1] - kp[16][1]) / 2
    return tx, b[3] - a


chains, active = [], []
for i, row in enumerate(rows):
    t, boxes = row[0], (row[1] or [])
    cand = []
    for p in boxes:
        kp = p['kpts']
        if not (kp[11][2] >= 0.2 and kp[12][2] >= 0.2):
            continue
        fx, fy = foot_v3(p)
        hx = (kp[11][0] + kp[12][0]) / 2
        hy = (kp[11][1] + kp[12][1]) / 2
        gf, sf = ray_params(fx, fy)
        if not all(map(math.isfinite, gf)) or abs(gf[0]) > 20 or gf[1] < -15 or gf[1] > 30:
            continue
        gh, sh = ray_params(hx, hy)
        cand.append(dict(t=t, gf=gf, sf=sf, gh=gh, sh=sh,
                         hx=hx, hy=hy, bh=(p['bbox'][3] - p['bbox'][1]) * VID_H))
    matched, nxt = set(), []
    for o in cand:
        best, bd = None, 1e9
        for ch in active:
            if id(ch) in matched or i - ch['last'] > 3:
                continue
            po = ch['o']
            dd = math.hypot((o['hx'] - po['hx']) * VID_W, (o['hy'] - po['hy']) * VID_H)
            if dd > 60 or not (0.6 <= (o['bh'] + 1) / (po['bh'] + 1) <= 1.6):
                continue
            if dd < bd:
                best, bd = ch, dd
        if best is None:
            ch = {'o': o, 'last': i, 'seq': []}
            chains.append(ch)
        else:
            ch = best
        ch['o'], ch['last'] = o, i
        ch['seq'].append((i, o))
        matched.add(id(ch))
        nxt.append(ch)
    for ch in active:
        if id(ch) not in matched and i - ch['last'] <= 3:
            nxt.append(ch)
    active = nxt
chains = [c for c in chains if len(c['seq']) >= 12]
print('串链 %d 条，最长 %d 帧' % (len(chains), max((len(c['seq']) for c in chains), default=0)))

# ---------------- §2 噪声底 + 髋高自标定 ----------------
print('\n=== §2 噪声底与髋高自标定 ===')
nf, nh, zcs, off = [], [], [], []
for ch in chains:
    Yf = np.array([o['gf'][1] for _, o in ch['seq']])
    Yh = np.array([o['gh'][1] for _, o in ch['seq']])
    nf.append(mad_std(np.diff(Yf, 2)))
    nh.append(mad_std(np.diff(Yh, 2)))
    best, bz = None, None
    for zc in np.arange(0.60, 1.41, 0.05):
        err = [abs((o['gh'][1] + zc * o['sh'][1]) - o['gf'][1]) for _, o in ch['seq']]
        m = q(err, .5)
        if best is None or m < best:
            best, bz = m, zc
    zcs.append(bz)
    off.append(q([(o['gh'][1] + bz * o['sh'][1]) - o['gf'][1] for _, o in ch['seq']], .5))
print('naive 地面读数的帧间噪声（二阶差分 MAD）：脚点中位 %.3f m，髋点中位 %.3f m'
      % (q(nf, .5), q(nh, .5)))
ZC = q(zcs, .5)
print('髋高 z_c 自标定：中位 %.2f m（p25 %.2f，p75 %.2f）' % (ZC, q(zcs, .25), q(zcs, .75)))
print('脚/髋地面读数系统偏差（髋−脚）：中位 %+.3f m，|偏差| 中位 %.3f m'
      % (q(off, .5), q([abs(x) for x in off], .5)))

# ---------------- §3 真实数据扫描 ----------------
cands = []
for ci, ch in enumerate(chains):
    seq = ch['seq']
    n = len(seq)
    T_ = np.array([o['t'] for _, o in seq])
    GF = np.array([o['gf'] for _, o in seq]); SF = np.array([o['sf'] for _, o in seq])
    GH = np.array([o['gh'] for _, o in seq]); SH = np.array([o['sh'] for _, o in seq])
    dY = np.abs(np.diff(GF[:, 1]))
    for a in range(0, n - 4):
        for L in range(4, min(21, n - a)):
            b = a + L
            T = T_[b] - T_[a]
            if T < 0.10 or T > 0.70 or dY[a:b].max() < 0.15:
                continue
            tau = T_[a:b + 1] - T_[a]
            r = g_scan(GF[a:b + 1], SF[a:b + 1], 0.0,
                       GH[a:b + 1], SH[a:b + 1], ZC, tau, T)
            r.update(ci=ci, a=a, b=b, T=T, t0=T_[a], t1=T_[b], n=L + 1, tau=tau,
                     G0f=GF[a:b + 1])
            cands.append(r)
print('\n=== §3 真实数据扫描（脚/髋各自拟合直线，共享 g）===')
print('候选窗口 %d 个' % len(cands))
ge = np.array([c['g'] for c in cands])
F = np.array([c['F'] for c in cands])
print('g_eff：p10 %.2f，中位 %.2f，p90 %.2f' % (q(ge, .1), q(ge, .5), q(ge, .9)))
print('F 统计量：p50 %.2f，p90 %.2f，p99 %.2f，max %.1f' % (q(F, .5), q(F, .9), q(F, .99), F.max()))
sig = [c for c in cands if c['F'] > 20]
print('F>20 的窗口 %d 个（%.2f%%）；其中 g_eff∈[6,14] 的 %d 个'
      % (len(sig), 100.0 * len(sig) / len(cands), sum(1 for c in sig if 6 <= c['g'] <= 14)))
if sig:
    gs = np.array([c['g'] for c in sig])
    print('F>20 的窗口里 g_eff 分布：p10 %.2f，中位 %.2f，p90 %.2f'
          % (q(gs, .1), q(gs, .5), q(gs, .9)))
    agree = [c for c in sig if abs(c['g_foot'] - c['g_hip']) <= 3.0]
    print('脚与髋独立给出的 g_eff 相差 ≤3 的窗口：%d 个（%.1f%%）'
          % (len(agree), 100.0 * len(agree) / len(sig)))

good = [c for c in cands if c['F'] > 20 and 6.0 <= c['g'] <= 14.0]
good.sort(key=lambda c: -c['F'])
picked = []
for c in good:
    if all(not (c['ci'] == k['ci'] and not (c['b'] < k['a'] or c['a'] > k['b'])) for k in picked):
        picked.append(c)
print('\n判据 F>20 且 g_eff∈[6,14]：通过 %d 个窗口，去重叠后 %d 段' % (len(good), len(picked)))
print('\n%-5s %-9s %6s %5s %7s %7s %7s %7s %8s %8s'
      % ('链', '起点', 'T(s)', '帧', 'g_eff', 'g脚', 'g髋', 'F', '腾空高m', '水平速'))
for c in sorted(picked, key=lambda c: c['t0'])[:25]:
    print('%-5d %-9s %6.3f %5d %7.2f %7.2f %7.2f %7.1f %8.3f %8.2f'
          % (c['ci'], '%d:%05.2f' % (int(c['t0'] // 60), c['t0'] % 60), c['T'], c['n'],
             c['g'], c['g_foot'], c['g_hip'], c['F'],
             G0 * c['T'] ** 2 / 8, math.hypot(c['sl'][0], c['sl'][1])))

print('\n=== §5 支撑脚分支：是否总有一只脚踩在地上（决定能不能用「接触」约束）===')
ZA = 0.08          # 踝关节离地高度
dd, spread, dv3 = [], [], []
# 用逐帧检测重算（踝关键点不在 obs 里，这里直接遍历原始行）
for i, row in enumerate(rows):
    for p in (row[1] or []):
        kp = p['kpts']
        if not all(kp[k][2] >= 0.2 for k in (11, 12, 15, 16)):
            continue
        fx, fy = foot_v3(p)
        gf, _ = ray_params(fx, fy)
        hx = (kp[11][0] + kp[12][0]) / 2
        hy = (kp[11][1] + kp[12][1]) / 2
        gh, sh = ray_params(hx, hy)
        Yh = gh[1] + ZC * sh[1]
        Ya = []
        for k in (15, 16):
            g, s = ray_params(kp[k][0], kp[k][1])
            Ya.append(g[1] + ZA * s[1])
        if not all(map(math.isfinite, (gf[1], Yh, Ya[0], Ya[1]))):
            continue
        dd.append(min(abs(Ya[0] - Yh), abs(Ya[1] - Yh)))
        spread.append(abs(Ya[0] - Ya[1]))
        dv3.append(abs(gf[1] - Yh))
print('检测数 %d' % len(dd))
print('两踝地面读数之差 |Y左−Y右|：中位 %.3f m，p75 %.3f，p90 %.3f'
      % (q(spread, .5), q(spread, .75), q(spread, .9)))
print('离髋读数最近的那只踝 |Y踝−Y髋|：中位 %.3f m，p75 %.3f，p90 %.3f'
      % (q(dd, .5), q(dd, .75), q(dd, .9)))
print('v3 脚点 |Y脚−Y髋|：中位 %.3f m，p75 %.3f，p90 %.3f'
      % (q(dv3, .5), q(dv3, .75), q(dv3, .9)))
print('→ 若「最近的那只踝」明显比 v3 脚点更贴近髋，说明存在可识别的支撑脚，'
      '接触约束可用；反之说明两只脚都在空中或噪声过大。')

for c in sorted([c for c in picked if c['T'] >= 0.25], key=lambda c: c['t0'])[:6]:
    print('链 %d  %d:%05.2f → %d:%05.2f  T=%.3f s  腾空高 %.3f m'
          % (c['ci'], int(c['t0'] // 60), c['t0'] % 60, int(c['t1'] // 60), c['t1'] % 60,
             c['T'], G0 * c['T'] ** 2 / 8))
    print('  %-6s %10s %10s %10s %10s' % ('帧', 'naive Y', '模型 Y', '差', '模型 z'))
    for k in range(c['n']):
        tau = c['tau'][k]
        Y = c['ic'][1] + c['sl'][1] * tau
        print('  %-6d %10.3f %10.3f %+10.3f %10.3f'
              % (k, c['G0f'][k][1], Y, c['G0f'][k][1] - Y, 0.5 * G0 * tau * (c['T'] - tau)))
