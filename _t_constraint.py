# 只读实验：把用户指出的两类约束落进「分支选择 / 髋高标定」
#
# 用户（2026-12-07）指出的、我此前**没有**用上的约束：
#   约束 1（直线）：地面垂心（重心在地面上的投影）按步保持直线。
#                   A 整体「几乎直线」，但**每一步**严格直线；B、C 只有一步 ⇒ 严格直线。
#   约束 2（弹道）：B 段重心在现实世界里是弹道抛物线 ⇒ Z(τ) = Z0 + Vz·τ − ½g·τ²，
#                   g = 9.81 **已知**，相机已标定 ⇒ 绝对尺度被钉死。
#
# §35.3 曾结论「直线度定不出髋高」，那是对的，但只对**常数**髋高成立：
#   图像轨迹若是一条直线，所有视线共面，视线∩{z=常数} 必是直线 ⇒ 常数高度误差只是
#   「绕相机脚点的相似缩放」，直线仍是直线。
# 但这里不一样：① 分支歧义给的是**逐帧变化**的高度误差 δ(t)，不是常数；
#                  ② 弹道段的图像轨迹是**曲线**（重心在起伏），视线不共面。
# 所以这两条约束是**真正的新方程**，本脚本量化它们到底能不能判开分支。
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_com_fit.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('SEGS = ('))
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C, ZA, P = G['C'], G['ZA'], G['P']
at_z, ray, seg, fmt, sphere_s = G['at_z'], G['ray'], G['seg'], G['fmt'], G['sphere_s']
VID_W, VID_H = G['VID_W'], G['VID_H']

G0 = 9.81
LS = LT = 0.43          # 小腿 / 大腿长（m），解剖合理值
ZH_LO, ZH_HI = 0.45, 1.15

SEGS = (('A 走 6 步', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))


def proj(X, Y, Z):
    X = np.asarray(X, float); Y = np.asarray(Y, float); Z = np.asarray(Z, float)
    w = P[2, 0] * X + P[2, 1] * Y + P[2, 2] * Z + P[2, 3]
    return ((P[0, 0] * X + P[0, 1] * Y + P[0, 2] * Z + P[0, 3]) / w,
            (P[1, 0] * X + P[1, 1] * Y + P[1, 2] * Z + P[1, 3]) / w)


def lm(f, th0, iters=80):
    """手写 Levenberg-Marquardt（无数值库），数值雅可比。"""
    th = np.array(th0, float)
    lam = 1e-3
    r = f(th)
    c = float(r @ r)
    for _ in range(iters):
        J = np.zeros((len(r), len(th)))
        for k in range(len(th)):
            e = np.zeros(len(th))
            e[k] = max(1e-7, abs(th[k]) * 1e-6)
            J[:, k] = (f(th + e) - r) / e[k]
        A = J.T @ J
        g = J.T @ r
        moved = False
        for _try in range(10):
            try:
                d = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            th2 = th + d
            r2 = f(th2)
            c2 = float(r2 @ r2)
            if c2 < c:
                th, r, c = th2, r2, c2
                lam = max(lam / 10, 1e-10)
                moved = True
                break
            lam *= 10
        if not moved:
            break
    return th, r


# ---------------- 骨架链候选（与 _t_leg_branch 同一算法） ----------------
def cands(d):
    out = {'L': [], 'R': []}
    for leg, an, kn, hp in (('L', d['anL'], d['knL'], d['hipL']),
                            ('R', d['anR'], d['knR'], d['hipR'])):
        if not (an and kn and hp):
            continue
        A = at_z(an[0], an[1], ZA)
        for sk in sphere_s(kn[0], kn[1], A, LS):
            if sk <= 0:
                continue
            K = C + sk * ray(kn[0], kn[1])
            for sh in sphere_s(hp[0], hp[1], K, LT):
                if sh <= 0:
                    continue
                H = C + sh * ray(hp[0], hp[1])
                if not (ZH_LO <= H[2] <= ZH_HI):
                    continue
                if not (ZA - 0.02 <= K[2] <= H[2] + 0.02):
                    continue
                out[leg].append({'Zh': float(H[2]), 'H': H, 'K': K})
        out[leg].sort(key=lambda c: c['Zh'])
    return out


# ---------------- 直线度工具 ----------------
def straight_stats(G2):
    """G2: Nx2 地面坐标。返回 (偏离直线中位, 最大, 直线总长)。"""
    c = G2.mean(axis=0)
    u, sv, vt = np.linalg.svd(G2 - c)
    dd = (G2 - c) @ vt[0]
    rr = (G2 - c) @ vt[1]
    return float(np.median(np.abs(rr))), float(np.abs(rr).max()), float(dd.max() - dd.min())


def lin_time_stats(G2, tau):
    """对时间做线性拟合后的残差（恒定速度假设）。"""
    A = np.vstack([np.ones(len(tau)), tau]).T
    out = []
    for k in (0, 1):
        coef = np.linalg.lstsq(A, G2[:, k], rcond=None)[0]
        out.append(G2[:, k] - A @ coef)
    r = np.hypot(out[0], out[1])
    return float(np.median(r)), float(r.max())


print('相机中心 C = (%.2f, %.2f, %.2f) m；踝高 z_a = %.2f m；Ls=Lt=%.2f m'
      % (C[0], C[1], C[2], ZA, LS))

# =====================================================================
# §1 弹道约束：6 参数拟合（g 已知）+ 7 参数（g 放开）作检验
# =====================================================================
print('\n' + '=' * 72)
print('§1 弹道约束：Z(τ)=Z0+Vz·τ−½g·τ²，水平匀速（腾空无水平外力）')
print('   未知量 6 个（X0,Y0,Z0,Vx,Vy,Vz），g=9.81 已知 ⇒ 每帧 2 方程，N≥3 即超定')
print('=' * 72)


def fit_ballistic(ts, obs, free_g=False, zfix=None):
    """zfix 给定 ⇒ 重心高度恒定（纯直线运动对照）；否则 Z(τ)=Z0+Vz·τ−½g·τ²。"""
    tau = ts - ts[0]

    def res(th):
        X0, Y0, Z0, Vx, Vy, Vz = th[:6]
        gg = th[6] if free_g else G0
        X = X0 + Vx * tau
        Y = Y0 + Vy * tau
        if zfix is not None:
            Z = np.full_like(tau, zfix)
        else:
            Z = Z0 + Vz * tau - 0.5 * gg * tau * tau
        u, v = proj(X, Y, Z)
        return np.concatenate([(u - obs[:, 0]) * VID_W, (v - obs[:, 1]) * VID_H])

    best = None
    for Z0 in (0.55, 0.70, 0.85, 1.00):
        gp = np.array([at_z(o[0], o[1], Z0) for o in obs])
        A = np.vstack([np.ones(len(tau)), tau]).T
        cx = np.linalg.lstsq(A, gp[:, 0], rcond=None)[0]
        cy = np.linalg.lstsq(A, gp[:, 1], rcond=None)[0]
        th0 = [cx[0], cy[0], Z0, cx[1], cy[1], 0.0] + ([G0] if free_g else [])
        th, r = lm(res, th0)
        rms = math.sqrt(float(r @ r) / len(r))
        if best is None or rms < best[0]:
            best = (rms, th, r)
    return best


def phys_ok(th):
    """拟合结果是否物理可接受（用来剔除退化解）。"""
    X0, Y0, Z0, Vx, Vy, Vz = th[:6]
    return (0.45 <= Z0 <= 1.25 and abs(Vz) <= 4.0
            and math.hypot(Vx, Vy) <= 9.0 and -3.0 <= X0 <= 9.5 and -6.0 <= Y0 <= 18.0)


def chain_Z(S):
    """每帧骨架链候选髋高（两条腿所有候选）。"""
    out = []
    for d in S:
        cs = cands(d)
        zs = [c['Zh'] for c in cs['L']] + [c['Zh'] for c in cs['R']]
        out.append(zs)
    return out


for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    ts = np.array([d['t'] for d in S])
    obs = np.array([d['hipM'] for d in S])
    print('\n--- %s：#%d，%s ~ %s，%d 帧 ---'
          % (name, tid, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))
    if len(S) < 8 or 'A ' in name:
        print('  （走步无腾空段 / 帧数不足，跳过弹道扫描）')
        continue
    dp = np.hypot(np.diff(obs[:, 0]) * VID_W, np.diff(obs[:, 1]) * VID_H)
    print('  髋中点图像位移：中位 %.2f px，p90 %.2f px' % (np.median(dp), np.percentile(dp, 90)))

    MINW = 7
    rows, n_deg = [], 0
    for i in range(len(S)):
        for j in range(i + MINW - 1, len(S)):
            rms, th, r = fit_ballistic(ts[i:j + 1], obs[i:j + 1])
            if not phys_ok(th):
                n_deg += 1
                continue
            rl, _, _ = fit_ballistic(ts[i:j + 1], obs[i:j + 1], zfix=th[2])
            rows.append((rms, rl, i, j, th))
    rows.sort(key=lambda x: x[0])
    print('  窗口 ≥%d 帧共 %d 个；其中 %d 个拟合退化（Z0/速度越界）已剔除，可接受 %d 个'
          % (MINW, n_deg + len(rows), n_deg, len(rows)))
    if not rows:
        print('  ★ 没有物理可接受的窗口')
        continue
    print('  残差最小的 5 个（括号内为「重心高度恒定」的对照残差）：')
    for rms, rl, i, j, th in rows[:5]:
        n = j - i + 1
        print('    %s~%s（%2d 帧 %.2fs）弹道 %.2f px（恒高 %.2f px）  Z0=%.3f Vz=%+.2f'
              % (fmt(ts[i]), fmt(ts[j]), n, ts[j] - ts[i], rms, rl, th[2], th[5]))
    rms, rl, i, j, th = rows[0]
    print('  ★ 最佳窗口 %s~%s（%d 帧 = %.2f s）：弹道残差 %.2f px vs 恒高 %.2f px'
          % (fmt(ts[i]), fmt(ts[j]), j - i + 1, ts[j] - ts[i], rms, rl))
    print('    Z0=%.3f m，Vz=%+.3f m/s，Vx=%+.2f，Vy=%+.2f m/s'
          % (th[2], th[5], th[3], th[4]))
    rms2, th2, _ = fit_ballistic(ts[i:j + 1], obs[i:j + 1], free_g=True)
    print('    g 放开：g_eff = %.2f m/s²（真腾空应≈9.81；纯地面移动≈0），残差 %.2f px'
          % (th2[6], rms2))
    # 弹道 vs 恒高：有多少窗口弹道明显更好
    better = sum(1 for a, b, *_ in rows if a < 0.7 * b)
    print('    弹道残差 < 0.7×恒高残差 的窗口：%d / %d（%.1f%%）'
          % (better, len(rows), 100.0 * better / len(rows)))
    # 与骨架链分支对比
    tau = ts[i:j + 1] - ts[i]
    Zb = th[2] + th[5] * tau - 0.5 * G0 * tau * tau
    cz = chain_Z(S)
    hit_lo = hit_hi = n_cmp = 0
    gaps = []
    for k, fi in enumerate(range(i, j + 1)):
        zs = sorted(cz[fi])
        if len(zs) < 2:
            continue
        n_cmp += 1
        lo, hi = zs[0], zs[-1]
        gaps.append(hi - lo)
        if abs(Zb[k] - lo) < abs(Zb[k] - hi):
            hit_lo += 1
        else:
            hit_hi += 1
    if n_cmp:
        print('    弹道 Z 更接近骨架链「低分支」%d 帧 / 「高分支」%d 帧（共 %d 帧）；'
              '两分支髋高差中位 %.3f m' % (hit_lo, hit_hi, n_cmp, np.median(gaps)))

# =====================================================================
# §2 直线约束能否判开分支
# =====================================================================
print('\n' + '=' * 72)
print('§2 直线约束：固定分支组合，看地面垂心轨迹的直线度')
print('=' * 72)

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    ts = np.array([d['t'] for d in S])
    tau = ts - ts[0]
    print('\n--- %s：#%d，%d 帧 ---' % (name, tid, len(S)))
    per = [cands(d) for d in S]
    for combo in (('L', 0, 'R', 0), ('L', 0, 'R', -1), ('L', -1, 'R', 0), ('L', -1, 'R', -1)):
        pts, used = [], []
        for k, (d, cs) in enumerate(zip(S, per)):
            cl, cr = cs[combo[0]], cs[combo[2]]
            if not cl or not cr:
                continue
            a = cl[combo[1]] if abs(combo[1]) < len(cl) else cl[-1]
            b = cr[combo[3]] if abs(combo[3]) < len(cr) else cr[-1]
            Hm = (a['H'] + b['H']) / 2
            pts.append(Hm[:2])
            used.append(k)
        if len(pts) < 8:
            print('  %s%+.0f %s%+.0f：可用帧 %d（太少）'
                  % (combo[0], combo[1], combo[2], combo[3], len(pts)))
            continue
        G2 = np.array(pts)
        tu = tau[used]
        med, mx, ln = straight_stats(G2)
        lt_med, lt_mx = lin_time_stats(G2, tu)
        print('  左腿%s 右腿%s：%d 帧  偏离直线 中位 %.3f / 最大 %.3f m  '
              '对时间线性残差 中位 %.3f m  轨迹长 %.2f m'
              % ('低' if combo[1] == 0 else '高', '低' if combo[3] == 0 else '高',
                 len(pts), med, mx, lt_med, ln))

# =====================================================================
# §3 分支歧义的真实形态：δ(t) 是不是常数？
# =====================================================================
print('\n' + '=' * 72)
print('§3 关键量：两分支的髋高差 δ(t) 随时间变化多少？')
print('   若 δ 恒定 ⇒ 绕相机脚点的相似缩放 ⇒ 直线约束**判不开**（与 §35.3 一致）')
print('   若 δ 变化 ⇒ 缩放因子逐帧变 ⇒ 直线被扭曲 ⇒ 约束**可用**')
print('=' * 72)

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n--- %s ---' % name)
    for leg in ('L', 'R'):
        dl, gz = [], []
        for d in S:
            cs = cands(d)[leg]
            if len(cs) < 2:
                continue
            lo, hi = cs[0], cs[-1]
            dl.append(hi['Zh'] - lo['Zh'])
            gz.append(float(np.hypot(*(lo['H'][:2] - hi['H'][:2]))))
        if len(dl) < 5:
            print('  %s 腿：只有 %d 帧有两个分支（不够）' % (leg, len(dl)))
            continue
        dl = np.array(dl)
        gz = np.array(gz)
        print('  %s 腿：%d 帧两分支  髋高差 δ 中位 %.3f m，'
              '**逐帧变化** 中位 %.4f m（相对 δ 的 %.1f%%）  '
              '地面位置差 中位 %.3f m、逐帧变化 中位 %.4f m'
              % (leg, len(dl), np.median(dl),
                 np.median(np.abs(np.diff(dl))),
                 100 * np.median(np.abs(np.diff(dl))) / max(1e-9, np.median(dl)),
                 np.median(gz), np.median(np.abs(np.diff(gz)))))
