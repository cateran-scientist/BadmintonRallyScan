# 只读实验：用用户标注的「落地/离地」时刻，只取**支撑腿**解骨架链。
#
# 用户标注（2026-12-07，A 段 #1）：
#   15.13 右离地 / 15.53 右落地 / 15.70 左离地 / 16.10 左落地 / 16.30 右离地 / 16.70 右落地
#   16.90 左离地 / 17.23 左落地 / 17.43 右离地 / 17.83 右落地 / 18.03 左离地 / 18.40 左落地
#   18.70 右离地 / 19.17 右落地
#
# 相比 §35~§37 的新东西：
#   1. 只用**支撑腿**解骨架链（之前两条腿都当 z_a=0.08 用，摆动腿那组候选是错的）；
#   2. 支撑期脚**钉在地面一点** ⇒ 踝的地面位置应是常数 ⇒ 直接量出噪声底 + 踝高变化；
#   3. 双脚支撑期两条腿都可信 ⇒ 「两腿髋高一致」第一次成为**合法**判据；
#   4. 步长可以**完全不看髋高**（踝高 0.08 已知）⇒ 独立检验髋路线。
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_com_fit.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('SEGS = ('))
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C, ZA, CONF = G['C'], G['ZA'], G['CONF']
seg, at_z, ray, sphere_s, fmt = G['seg'], G['at_z'], G['ray'], G['sphere_s'], G['fmt']
VID_W, VID_H = G['VID_W'], G['VID_H']

TID, T0, T1 = 1, 15.04, 19.30

# (时刻, 脚, 事件)  —— 脚用 'L'/'R'（按用户表里的「左脚/右脚」原文）
EV = [(15.13, 'R', 'up'), (15.53, 'R', 'down'), (15.70, 'L', 'up'), (16.10, 'L', 'down'),
      (16.30, 'R', 'up'), (16.70, 'R', 'down'), (16.90, 'L', 'up'), (17.23, 'L', 'down'),
      (17.43, 'R', 'up'), (17.83, 'R', 'down'), (18.03, 'L', 'up'), (18.40, 'L', 'down'),
      (18.70, 'R', 'up'), (19.17, 'R', 'down')]

# 由事件表推出逐时刻的支撑状态：{'L': bool, 'R': bool}
# 规则：某脚 'up' 之前是支撑，'up'~'down' 之间是摆动，'down' 之后是支撑。
# 段首之前两只脚都按支撑处理（未知，按支撑更保守）。
def support_state(t):
    st = {'L': True, 'R': True}
    for te, foot, ev in EV:
        if t >= te:
            st[foot] = (ev == 'down')
    return st


# 支撑段（连续支撑区间），用来做「脚钉在一点」的检验
def support_runs():
    """返回 [(foot, t_start, t_end)]：每段是该脚连续踩地的区间。"""
    runs = []
    for foot in ('L', 'R'):
        ups = [te for te, f, ev in EV if f == foot and ev == 'up']
        dns = [te for te, f, ev in EV if f == foot and ev == 'down']
        # 段首到第一次 up
        if ups:
            runs.append((foot, T0, ups[0]))
        for k, tu in enumerate(ups):
            td = dns[k] if k < len(dns) else T1
            runs.append((foot, td, ups[k + 1] if k + 1 < len(ups) else T1))
    runs.sort(key=lambda r: r[1])
    return runs


S = seg(TID, T0, T1)
print('相机 C = (%.2f, %.2f, %.2f) m；踝高 z_a = %.2f m' % (C[0], C[1], C[2], ZA))
print('A 段 #%d：%s ~ %s，%d 帧' % (TID, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))

# ------------------------------------------------------------------
# §1 「左/右」是球员自己的左右还是画面左右？—— 用数据判
#     标注为「离地」的那只脚，在其摆动区间内图像位移应明显更大
# ------------------------------------------------------------------
print('\n=== §1 判定「左脚/右脚」指的是哪一只（kpt15 / kpt16）===')
for name, key in (('kpt15（左髋11 侧的踝）', 'anL'), ('kpt16（右髋12 侧的踝）', 'anR')):
    tot = []
    for te, foot, ev in EV:
        if ev != 'up':
            continue
        td = [t2 for t2, f2, e2 in EV if f2 == foot and e2 == 'down' and t2 > te]
        if not td:
            continue
        a = [d for d in S if te <= d['t'] <= td[0]]
        if len(a) < 3:
            continue
        p = np.array([d[key] for d in a if d[key]])
        if len(p) < 3:
            continue
        tot.append(float(np.hypot(*(p[-1] - p[0])) * VID_W))
    print('  %-24s 标注摆动区间内首尾图像位移：中位 %.1f px（%d 段）'
          % (name, np.median(tot) if tot else float('nan'), len(tot)))

# 静息对照：标注为支撑的区间里位移应更小
for name, key in (('kpt15', 'anL'), ('kpt16', 'anR')):
    tot = []
    for foot, a0, a1 in support_runs():
        if a1 - a0 < 0.15:
            continue
        a = [d for d in S if a0 <= d['t'] <= a1]
        p = np.array([d[key] for d in a if d[key]])
        if len(p) < 3:
            continue
        tot.append(float(np.hypot(*(p[-1] - p[0])) * VID_W))
    print('  %-24s 标注支撑区间内首尾图像位移：中位 %.1f px（%d 段）'
          % (name, np.median(tot) if tot else float('nan'), len(tot)))

# ------------------------------------------------------------------
# §2 支撑期脚钉在一点：踝的地面读数应恒定
# ------------------------------------------------------------------
print('\n=== §2 支撑期「脚钉在地面一点」检验（踝的地面读数应恒定）===')
print('%-4s %-16s %5s %9s %9s %9s %9s' %
      ('脚', '区间', '帧数', 'X中位', 'Y中位', 'Y漂移', '逐帧抖动'))
runs = support_runs()
planted = {}
for foot, a0, a1 in runs:
    key = 'anL' if foot == 'L' else 'anR'
    a = [d for d in S if a0 <= d['t'] <= a1 and d[key]]
    if len(a) < 3:
        continue
    G0 = np.array([at_z(d[key][0], d[key][1], ZA) for d in a])
    drift = G0[-1][1] - G0[0][1]
    jit = np.median(np.hypot(np.diff(G0[:, 0]), np.diff(G0[:, 1])))
    planted[(foot, a0)] = (float(np.median(G0[:, 0])), float(np.median(G0[:, 1])))
    print('%-4s %-16s %5d %9.3f %9.3f %+9.3f %9.4f'
          % (foot, '%s~%s' % (fmt(a0), fmt(a1)), len(a),
             np.median(G0[:, 0]), np.median(G0[:, 1]), drift, jit))

# ------------------------------------------------------------------
# §3 步长：完全不看髋高（踝高已知）
# ------------------------------------------------------------------
print('\n=== §3 步长（只用踩地踝的地面位置，不涉及髋高）===')
seq = []
for foot, a0, a1 in runs:
    if (foot, a0) in planted:
        seq.append((a0, foot, planted[(foot, a0)]))
seq.sort()
for i in range(1, len(seq)):
    t0, f0, p0 = seq[i - 1]
    t1, f1, p1 = seq[i]
    d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    print('  %s %s → %s %s：步长 %.3f m（ΔX %+.3f，ΔY %+.3f）'
          % (fmt(t0), f0, fmt(t1), f1, d, p1[0] - p0[0], p1[1] - p0[1]))
if len(seq) >= 2:
    p0, p1 = seq[0][2], seq[-1][2]
    print('  踩地踝首尾位移 %.3f m；相邻踩地位置平均间距 %.3f m'
          % (math.hypot(p1[0] - p0[0], p1[1] - p0[1]),
             np.mean([math.hypot(seq[i][2][0] - seq[i - 1][2][0],
                                 seq[i][2][1] - seq[i - 1][2][1])
                      for i in range(1, len(seq))])))

# ------------------------------------------------------------------
# §4 只用支撑腿解骨架链
# ------------------------------------------------------------------
LS = LT = 0.43
ZH_LO, ZH_HI = 0.45, 1.15


def chain(d, foot):
    """只沿一条腿解：踝(踩地 z_a) → 膝 → 髋。返回候选列表。"""
    an, kn, hp = (d['anL'], d['knL'], d['hipL']) if foot == 'L' else (d['anR'], d['knR'], d['hipR'])
    if not (an and kn and hp):
        return []
    A = at_z(an[0], an[1], ZA)
    out = []
    for sk in sphere_s(kn[0], kn[1], A, LS):
        if sk <= 0:
            continue
        K = C + sk * ray(kn[0], kn[1])
        for sh in sphere_s(hp[0], hp[1], K, LT):
            if sh <= 0:
                continue
            H = C + sh * ray(hp[0], hp[1])
            out.append({'Zh': float(H[2]), 'Kz': float(K[2]), 'H': H, 'K': K})
    return out


def phys_ok(c):
    return (ZA - 0.02 <= c['Kz'] <= c['Zh'] + 0.02) and (ZH_LO <= c['Zh'] <= ZH_HI)


print('\n=== §4 只用支撑腿解骨架链（Ls=Lt=%.2f）===' % LS)
n_fr = n_any = n_phys = n_uniq = 0
spreads, dz_gap = [], []
per_frame = []
for d in S:
    st = support_state(d['t'])
    feet = [f for f in ('L', 'R') if st[f]]
    n_fr += 1
    cs = []
    for f in feet:
        cs += [dict(c, leg=f) for c in chain(d, f)]
    if not cs:
        per_frame.append(None)
        continue
    n_any += 1
    ok = [c for c in cs if phys_ok(c)]
    if not ok:
        per_frame.append(None)
        continue
    n_phys += 1
    zs = sorted(c['Zh'] for c in ok)
    spreads.append(zs[-1] - zs[0])
    if len(ok) == 1:
        n_uniq += 1
    per_frame.append(ok)
print('  帧数 %d；有候选 %d；物理约束后有解 %d；只剩 1 个解 %d'
      % (n_fr, n_any, n_phys, n_uniq))
if spreads:
    print('  同帧候选髋高跨度：中位 %.3f m，p90 %.3f m，最大 %.3f m'
          % (np.median(spreads), np.percentile(spreads, 90), max(spreads)))

# ------------------------------------------------------------------
# §5 双脚支撑期：两腿髋高一致性（现在才合法）
# ------------------------------------------------------------------
print('\n=== §5 双脚支撑期：两条腿给出的髋高应当一致 ===')
ds, gaps, n_dbl = [], [], 0
for d, ok in zip(S, per_frame):
    if not ok:
        continue
    st = support_state(d['t'])
    if not (st['L'] and st['R']):
        continue
    zl = [c['Zh'] for c in ok if c['leg'] == 'L']
    zr = [c['Zh'] for c in ok if c['leg'] == 'R']
    if not (zl and zr):
        continue
    n_dbl += 1
    m = min(abs(a - b) for a in zl for b in zr)
    ds.append(m)
    gaps.append(max(zl) - min(zl))
print('  双脚支撑且两腿都有解的帧：%d' % n_dbl)
if ds:
    print('  两腿髋高最小差：中位 %.3f m，p90 %.3f m（越小越好）'
          % (np.median(ds), np.percentile(ds, 90)))
    print('  同帧候选髋高跨度（仅双脚支撑帧）：中位 %.3f m，p90 %.3f m'
          % (np.median(gaps), np.percentile(gaps, 90)))
    print('  差 < 0.02 m 的帧：%d（%.0f%%）；< 0.05 m：%d（%.0f%%）'
          % (sum(1 for x in ds if x < 0.02), 100.0 * sum(1 for x in ds if x < 0.02) / len(ds),
             sum(1 for x in ds if x < 0.05), 100.0 * sum(1 for x in ds if x < 0.05) / len(ds)))

# ------------------------------------------------------------------
# §6 时间维：选一条总变化最小的髋高序列（DP），看结果
# ------------------------------------------------------------------
print('\n=== §6 时间维 DP（总变化最小）选出的髋高序列 ===')
idx = [i for i, ok in enumerate(per_frame) if ok]
if idx:
    n = len(idx)
    best = []
    for k, i in enumerate(idx):
        cs = per_frame[i]
        zs = sorted(c['Zh'] for c in cs)
        med = zs[len(zs) // 2]
        best.append([(c, abs(c['Zh'] - med), None) for c in cs])
    for k in range(1, n):
        prev = best[k - 1]
        for j, (c, c0, _) in enumerate(best[k]):
            bp = min(prev, key=lambda p: p[1] + abs(c['Zh'] - p[0]['Zh']))
            best[k][j] = (c, c0 + bp[1] + abs(c['Zh'] - bp[0]['Zh']), bp)
    j = min(range(len(best[-1])), key=lambda k: best[-1][k][1])
    chosen = {}
    for k in range(n - 1, -1, -1):
        c = best[k][j][0]
        chosen[idx[k]] = c
        p = best[k][j][2]
        if p is None:
            break
        j = next(q for q, e in enumerate(best[k - 1]) if e[0] is p[0])
    zz = [chosen[i]['Zh'] for i in idx]
    print('  髋高：中位 %.3f m（p10 %.3f / p90 %.3f），帧间变化中位 %.4f m'
          % (np.median(zz), np.percentile(zz, 10), np.percentile(zz, 90),
             np.median([abs(b - a) for a, b in zip(zz, zz[1:])])))
    # 重心垂心
    Gs, ts = [], []
    for i in idx:
        d = S[i]
        Gs.append(at_z(d['hipM'][0], d['hipM'][1], chosen[i]['Zh']))
        ts.append(d['t'])
    Gs = np.array(Gs)
    ts = np.array(ts)
    print('  重心垂心：X %.2f~%.2f，Y %.2f~%.2f；首尾位移 %.3f m'
          % (Gs[:, 0].min(), Gs[:, 0].max(), Gs[:, 1].min(), Gs[:, 1].max(),
             float(np.hypot(*(Gs[-1][:2] - Gs[0][:2])))))
    # 每一步的直线度（按标注的摆动区间切）
    print('  分步直线度（垂心轨迹，按标注的摆动区间切）：')
    steps = []
    for te, foot, ev in EV:
        if ev != 'up':
            continue
        td = [t2 for t2, f2, e2 in EV if f2 == foot and e2 == 'down' and t2 > te]
        if not td:
            continue
        steps.append((te, td[0], foot))
    for a0, a1, foot in steps:
        m = (ts >= a0) & (ts <= a1)
        if m.sum() < 3:
            continue
        p = Gs[m]
        c = p.mean(axis=0)
        u, sv, vt = np.linalg.svd(p - c)
        r = (p - c) @ vt[1]
        dd = (p - c) @ vt[0]
        print('    %s~%s（%s 摆动，%2d 帧）：走 %.3f m，偏离直线 中位 %.3f / 最大 %.3f m'
              % (fmt(a0), fmt(a1), foot, int(m.sum()), dd.max() - dd.min(),
                 np.median(np.abs(r)), np.abs(r).max()))
    # 垂心在支撑段的「钉住」程度：单支撑期垂心应继续匀速前进（不是钉住）
    print('  髋高在单支撑 / 双支撑期的中位：', end='')
    for tag, cond in (('单支撑', lambda t: sum(support_state(t).values()) == 1),
                      ('双支撑', lambda t: sum(support_state(t).values()) == 2)):
        v = [chosen[i]['Zh'] for i in idx if cond(S[i]['t'])]
        print(' %s %.3f m（%d 帧）' % (tag, np.median(v) if v else float('nan'), len(v)), end='')
    print()

# ------------------------------------------------------------------
# §7 支撑期踝高变化：固定踩地 XY，由踝的图像点反解 z_a(t)
# ------------------------------------------------------------------
print('\n=== §7 支撑期踝高变化（固定踩地 XY，由踝图像点反解 z_a）===')
print('%-4s %-16s %5s %9s %9s %9s %9s' %
      ('脚', '区间', '帧数', 'z_a中位', 'z_a起', 'z_a止', '射线脱靶'))
for foot, a0, a1 in runs:
    if (foot, a0) not in planted:
        continue
    key = 'anL' if foot == 'L' else 'anR'
    Xa, Ya = planted[(foot, a0)]
    a = [d for d in S if a0 <= d['t'] <= a1 and d[key]]
    if len(a) < 3:
        continue
    zs, miss = [], []
    for d in a:
        dr = ray(d[key][0], d[key][1])
        # 水平两方程一未知 s → 最小二乘；残差 = 射线与竖直线的水平脱靶
        A = np.array([[dr[0], -1.0], [dr[1], 0.0]])
        b = np.array([Xa - C[0], Ya - C[1]])
        # 解 C_xy + s*d_xy = (Xa,Ya) 的最小二乘
        M = np.array([[dr[0]], [dr[1]]])
        s = float((M.T @ np.array([Xa - C[0], Ya - C[1]]))[0] / (M.T @ M)[0][0])
        p = C + s * dr
        zs.append(float(p[2]))
        miss.append(float(math.hypot(p[0] - Xa, p[1] - Ya)))
    print('%-4s %-16s %5d %9.3f %9.3f %9.3f %9.3f'
          % (foot, '%s~%s' % (fmt(a0), fmt(a1)), len(a),
             np.median(zs), zs[0], zs[-1], np.median(miss)))
