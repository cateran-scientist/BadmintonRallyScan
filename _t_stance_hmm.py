# 只读实验：分支 A 的支撑判据 —— 帧间位移 + 双脚联合 Viterbi（4 状态）。
#
# 上一轮诊断的结论：
#   · 理想支撑标记下，锚定+插值的 B̂ 误差 0.011~0.072 m（naive 0.43~1.62 m）→ 方法成立
#   · 但「窗内跨度」判据在快速步法下召回 0~4%：支撑段只有 5 帧，窗 9 帧必然跨出
#   · 远端纵深 0.1 m/帧 仅 3.1 px，与踝关键点噪声 σ≈2.5 px 同量级 → 单帧也难分
#
# 这一版：观测用**帧间位移**（窗长 1，时间分辨率最高），靠**时间结构**压噪声：
#   状态 = (左脚支撑?, 右脚支撑?) ∈ 4 态；把用户给的物理约束
#   「业余球员大部分时间至少一只脚踩地」写成对 (摆动, 摆动) 态的转移惩罚。
#
# 不改 index.html / app_server.py，不碰 8766。数据只用第二步 ylp640_320。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_320'
ZA = 0.08
SIG_KP = 2.5           # 踝关键点单帧噪声（px，实测二阶差分 MAD）
SIG_STILL = SIG_KP * math.sqrt(2)   # 支撑脚帧间位移的 σ
SIG_SWING = 18.0       # 摆动脚帧间位移的 σ（宽）
SWITCH_COST = 2.2     # 换脚/起落 的对数惩罚
AIR_COST = 4.0        # 进入/保持双脚腾空 的对数惩罚
MINRUN = 3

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


def reading(u, v, z):
    g, s = ray_params(u / VID_W, v / VID_H)
    return g + z * s


def q(v, p):
    v = sorted(x for x in v if x is not None and math.isfinite(x))
    return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')


def pct(a, b):
    return 100.0 * a / b if b else float('nan')


# ---------------- 联合 Viterbi 支撑检测 ----------------
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]   # 1 = 摆动


def _emit(d, swing):
    """帧间位移 d（px）的对数似然。半正态。"""
    s = SIG_SWING if swing else SIG_STILL
    return -0.5 * (d / s) ** 2 - math.log(s)


def _trans_cost(a, b):
    """a→b 的对数惩罚。"""
    na, nb = sum(a), sum(b)
    c = 0.0
    if a != b:
        c += SWITCH_COST
    if na == 2:
        c += AIR_COST            # 离开腾空态
    if nb == 2:
        c += AIR_COST            # 进入腾空态
    return c


def viterbi_stance(trL, trR):
    """trL/trR: {帧号: (u,v)}。返回 {'L': {i: bool支撑}, 'R': {...}}。"""
    idx = sorted(set(trL) & set(trR))
    if len(idx) < 4:
        return None
    dL, dR = {}, {}
    for a, b in zip(idx, idx[1:]):
        if b - a != 1:
            continue
        dL[b] = math.hypot(trL[b][0] - trL[a][0], trL[b][1] - trL[a][1])
        dR[b] = math.hypot(trR[b][0] - trR[a][0], trR[b][1] - trR[a][1])
    seq = [i for i in idx if i in dL]
    if len(seq) < 4:
        return None
    n = len(seq)
    S = len(STATES)
    cost = np.zeros((n, S))
    back = np.zeros((n, S), int)
    for k, i in enumerate(seq):
        e = [(_emit(dL[i], s[0]) + _emit(dR[i], s[1])) for s in STATES]
        if k == 0:
            cost[k] = e
            continue
        for j in range(S):
            cand = [cost[k - 1][m] - _trans_cost(STATES[m], STATES[j]) for m in range(S)]
            bm = int(np.argmax(cand))
            cost[k][j] = cand[bm] + e[j]
            back[k][j] = bm
    path = [int(np.argmax(cost[n - 1]))]
    for k in range(n - 1, 0, -1):
        path.append(int(back[k][path[-1]]))
    path.reverse()
    out = {'L': {}, 'R': {}}
    for k, i in enumerate(seq):
        out['L'][i] = STATES[path[k]][0] == 0
        out['R'][i] = STATES[path[k]][1] == 0
    # 强制最短支撑段
    for f in ('L', 'R'):
        cur = []
        for i in sorted(out[f]):
            if out[f][i]:
                cur.append(i)
            else:
                if 0 < len(cur) < MINRUN:
                    for j in cur:
                        out[f][j] = False
                cur = []
        if 0 < len(cur) < MINRUN:
            for j in cur:
                out[f][j] = False
    return out


def solve(trL, trR, stc, z_a):
    """锚定（段内中位）+ 摆动段线性插值 → 每帧两脚地面位置与中点。"""
    pos = {}
    for f, tr in (('L', trL), ('R', trR)):
        flags = stc[f]
        rr, cur = [], []
        for i in sorted(tr):
            if flags.get(i, False):
                cur.append(i)
            else:
                if cur:
                    rr.append((cur[0], cur[-1])); cur = []
        if cur:
            rr.append((cur[0], cur[-1]))
        anc = []
        for (i0, i1) in rr:
            pts = [reading(tr[i][0], tr[i][1], z_a) for i in range(i0, i1 + 1) if i in tr]
            pts = [p for p in pts if all(map(math.isfinite, p))]
            if not pts:
                continue
            anc.append((i0, i1, float(np.median([p[0] for p in pts])),
                        float(np.median([p[1] for p in pts]))))
        if not anc:
            continue
        pf = {}
        for i in sorted(tr):
            hit = [a for a in anc if a[0] <= i <= a[1]]
            if hit:
                pf[i] = (hit[0][2], hit[0][3]); continue
            pv = [a for a in anc if a[1] < i]; nx = [a for a in anc if a[0] > i]
            if pv and nx:
                a, b = pv[-1], nx[0]
                w = (i - a[1]) / float(b[0] - a[1])
                pf[i] = (a[2] + w * (b[2] - a[2]), a[3] + w * (b[3] - a[3]))
            elif pv:
                pf[i] = (pv[-1][2], pv[-1][3])
            elif nx:
                pf[i] = (nx[0][2], nx[0][3])
        pos[f] = pf
    if 'L' not in pos or 'R' not in pos:
        return {}
    out = {}
    for i in set(pos['L']) & set(pos['R']):
        out[i] = ((pos['L'][i][0] + pos['R'][i][0]) / 2, (pos['L'][i][1] + pos['R'][i][1]) / 2)
    return out


# ---------------- 合成自检 ----------------
rng = np.random.default_rng(11)


def sim_gait(n, fps, vx, vy, step_T, duty, h_sw, X0, Y0, z_a, noise_px):
    T = n / fps
    t = np.arange(n) / fps
    stance = duty * step_T
    nsteps = int(T / step_T) + 4
    tk = [k * step_T for k in range(nsteps)]
    spot = [np.array([X0 + vx * min(tt + stance / 2, T), Y0 + vy * min(tt + stance / 2, T)])
            for tt in tk]
    feet, stc = {}, {}
    for f, off in (('L', 0), ('R', 1)):
        ks = [k for k in range(nsteps) if k % 2 == off]
        Pm = np.zeros((n, 2)); Z = np.zeros(n); S = np.zeros(n, bool)
        for i, ti in enumerate(t):
            cur = [k for k in ks if tk[k] <= ti]
            if not cur:
                Pm[i] = spot[ks[0]]; Z[i] = z_a; S[i] = True
                continue
            k = cur[-1]
            if ti <= tk[k] + stance:
                Pm[i] = spot[k]; Z[i] = z_a; S[i] = True
            else:
                k2 = k + 2
                if k2 not in ks:
                    Pm[i] = spot[k]; Z[i] = z_a; S[i] = True
                    continue
                s = min(max((ti - tk[k] - stance) / (tk[k2] - tk[k] - stance), 0.0), 1.0)
                Pm[i] = spot[k] + s * (spot[k2] - spot[k])
                Z[i] = z_a + h_sw * math.sin(math.pi * s)
        feet[f] = (Pm, Z); stc[f] = S
    truth = (feet['L'][0] + feet['R'][0]) / 2
    tr = {}
    for f in ('L', 'R'):
        tr[f] = {}
        for i in range(n):
            X, Y = feet[f][0][i]; z = feet[f][1][i]
            u, v = proj(X, Y, z)
            tr[f][i] = (u * VID_W + rng.normal(0, noise_px), v * VID_H + rng.normal(0, noise_px))
    return truth, feet, stc, tr


SCENES = (
    ('走步 1.5 m/s（双支撑）', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
    ('小步跑 3 m/s', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
    ('交叉步 3.5 m/s 远端', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
    ('垫步（0.06 s 腾空）', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
    ('双脚跳（0.25 s 腾空）', (0.2, 1.0, 0.45, 0.40, 0.30, 3.05, 9.0)),
)

print('=== §1 联合 Viterbi 判据 vs 理想标记（合成，σ=2.5 px，踝高 %.2f m）===' % ZA)
print('%-26s %8s %8s %10s %10s %10s'
      % ('场景', '召回', '精确', '理想B̂', 'ViterbiB̂', 'naive'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in SCENES:
    tp = fp = fn = 0
    ei, ev, en = [], [], []
    for _ in range(15):
        truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, 2.5)
        det = viterbi_stance(tr['L'], tr['R'])
        if det is None:
            continue
        for f in ('L', 'R'):
            for i in det[f]:
                if i < 10 or i > 80:
                    continue
                gt = bool(stc[f][i]); pr = det[f][i]
                tp += int(gt and pr); fp += int((not gt) and pr); fn += int(gt and not pr)
        ideal = solve(tr['L'], tr['R'], {f: {i: bool(stc[f][i]) for i in range(90)}
                                         for f in ('L', 'R')}, ZA)
        got = solve(tr['L'], tr['R'], det, ZA)
        for i in range(10, 80):
            if i in ideal:
                ei.append(abs(ideal[i][1] - truth[i][1]))
            if i in got:
                ev.append(abs(got[i][1] - truth[i][1]))
            gl, sl = ray_params(tr['L'][i][0] / VID_W, tr['L'][i][1] / VID_H)
            gr, sr = ray_params(tr['R'][i][0] / VID_W, tr['R'][i][1] / VID_H)
            en.append(abs(((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2 - truth[i][1]))
    print('%-26s %7.1f%% %7.1f%% %10.3f %10.3f %10.3f'
          % (label, pct(tp, tp + fn), pct(tp, tp + fp), q(ei, .5), q(ev, .5), q(en, .5)))
print('理想B̂ = 完美支撑标记的锚定+插值（方法上限）；ViterbiB̂ = 实际判据；naive = 现状 v3 做法。')
print('单位：纵深误差中位（m）。')

print('\n=== §2 判据参数敏感度（小步跑 + 交叉步，σ=2.5 px）===')
print('%-10s %-10s %8s %8s %10s' % ('SIG_SWING', 'AIR_COST', '召回', '精确', 'B̂ ΔY'))
for sw in (12.0, 18.0, 26.0):
    for air in (2.0, 4.0, 7.0):
        globals()['SIG_SWING'] = sw
        globals()['AIR_COST'] = air
        tp = fp = fn = 0
        ev = []
        for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in SCENES[1:3]:
            for _ in range(8):
                truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, 2.5)
                det = viterbi_stance(tr['L'], tr['R'])
                if det is None:
                    continue
                for f in ('L', 'R'):
                    for i in det[f]:
                        if i < 10 or i > 80:
                            continue
                        gt = bool(stc[f][i]); pr = det[f][i]
                        tp += int(gt and pr); fp += int((not gt) and pr); fn += int(gt and not pr)
                got = solve(tr['L'], tr['R'], det, ZA)
                for i in range(10, 80):
                    if i in got:
                        ev.append(abs(got[i][1] - truth[i][1]))
        print('%-10s %-10s %7.1f%% %7.1f%% %10.3f'
              % ('%.0f px' % sw, '%.1f' % air, pct(tp, tp + fn), pct(tp, tp + fp), q(ev, .5)))
globals()['SIG_SWING'] = 18.0
globals()['AIR_COST'] = 4.0

# ---------------- 真实数据 ----------------
d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows = d['people'][VAR]
FPS = d.get('fps') or (1.0 / (rows[1][0] - rows[0][0]))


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
    return tx * VID_W, (b[3] - a) * VID_H


chains, active = [], []
for i, row in enumerate(rows):
    t, boxes = row[0], (row[1] or [])
    cand = []
    for p in boxes:
        kp = p['kpts']
        if not (kp[11][2] >= 0.2 and kp[12][2] >= 0.2):
            continue
        hx = (kp[11][0] + kp[12][0]) / 2 * VID_W
        hy = (kp[11][1] + kp[12][1]) / 2 * VID_H
        fx, fy = foot_v3(p)
        gf = reading(fx, fy, 0.0)
        if not all(map(math.isfinite, gf)) or abs(gf[0]) > 20 or gf[1] < -15 or gf[1] > 30:
            continue
        cand.append(dict(i=i, t=t, hx=hx, hy=hy, bh=(p['bbox'][3] - p['bbox'][1]) * VID_H,
                         fu=fx, fv=fy, gf=gf,
                         L=(kp[15][0] * VID_W, kp[15][1] * VID_H),
                         R=(kp[16][0] * VID_W, kp[16][1] * VID_H)))
    matched, nxt = set(), []
    for o in cand:
        best, bd = None, 1e9
        for ch in active:
            if id(ch) in matched or i - ch['last'] > 3:
                continue
            po = ch['o']
            dd = math.hypot(o['hx'] - po['hx'], o['hy'] - po['hy'])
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
        ch['seq'].append(o)
        matched.add(id(ch))
        nxt.append(ch)
    for ch in active:
        if id(ch) not in matched and i - ch['last'] <= 3:
            nxt.append(ch)
    active = nxt
chains = [c for c in chains if len(c['seq']) >= 12]
print('\nfps %.1f，串链 %d 条' % (FPS, len(chains)))

print('\n=== §3 真实数据：联合 Viterbi 的支撑覆盖率与段长 ===')
n1 = n2 = n0 = tot = 0
seglen = []
res_all = []
for ch in chains:
    trL = {o['i']: o['L'] for o in ch['seq']}
    trR = {o['i']: o['R'] for o in ch['seq']}
    det = viterbi_stance(trL, trR)
    if det is None:
        continue
    for f in ('L', 'R'):
        cur = []
        for i in sorted(det[f]):
            if det[f][i]:
                cur.append(i)
            else:
                if cur:
                    seglen.append(len(cur)); cur = []
        if cur:
            seglen.append(len(cur))
    for i in set(det['L']) & set(det['R']):
        tot += 1
        k = int(det['L'][i]) + int(det['R'][i])
        if k == 2:
            n2 += 1
        elif k == 1:
            n1 += 1
        else:
            n0 += 1
    mid = solve(trL, trR, det, ZA)
    v3 = {o['i']: o['gf'] for o in ch['seq']}
    res_all.append((ch, det, mid, v3))
print('≥1 脚支撑 %.2f%%，双脚支撑 %.2f%%，无支撑 %.2f%%（%d 帧次）'
      % (pct(n1 + n2, tot), pct(n2, tot), pct(n0, tot), tot))
print('支撑段 %d 个；段长中位 %d 帧（%.0f ms），p25 %d，p75 %d'
      % (len(seglen), q(seglen, .5), q(seglen, .5) * 1000.0 / FPS, q(seglen, .25), q(seglen, .75)))

print('\n=== §4 真实数据：速度合理性（每帧位移超限率）===')
print('%-22s %12s %12s %12s %12s' % ('估计量', 'ΔY>0.40', 'ΔY>0.60', 'ΔX>0.40', '样本'))
for name, pick in (('v3 脚点（现状）', 'v3'), ('B̂ 中点（Viterbi）', 'mid')):
    dY, dX = [], []
    for ch, det, mid, v3 in res_all:
        if pick == 'v3':
            seq = [(o['i'], o['gf']) for o in ch['seq']]
        else:
            seq = [(i, mid[i]) for i in sorted(mid)]
        for (a, pa), (b, pb) in zip(seq, seq[1:]):
            if b - a != 1:
                continue
            dX.append(abs(pb[0] - pa[0])); dY.append(abs(pb[1] - pa[1]))
    print('%-22s %11.3f%% %11.3f%% %11.3f%% %12d'
          % (name, pct(sum(1 for x in dY if x > .40), len(dY)),
             pct(sum(1 for x in dY if x > .60), len(dY)),
             pct(sum(1 for x in dX if x > .40), len(dX)), len(dY)))
print('注意：B̂ 走锚点+插值，天然比逐帧读数平滑，不能只凭超限率低就判好。')

print('\n=== §5 与 v3 的差（真实数据）===')
dd = []
for ch, det, mid, v3 in res_all:
    for i in sorted(mid):
        if i in v3:
            dd.append(mid[i][1] - v3[i][1])
print('B̂_Y − v3_Y：中位 %+.3f m，|差| 中位 %.3f m，p90 %.3f m'
      % (q(dd, .5), q([abs(x) for x in dd], .5), q([abs(x) for x in dd], .90)))

print('\n=== §7 系统偏差核查：B̂ − v3 的 +0.227 m 是定义差异还是估计偏置 ===')
print('（a）合成数据里的**有符号**偏差（真值 = 两脚地面位置中点）')
print('%-26s %12s %12s %12s' % ('场景', 'naive 有符号', '理想B̂ 有符号', 'ViterbiB̂ 有符号'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in SCENES[:3]:
    bn, bi, bv = [], [], []
    for _ in range(12):
        truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, 2.5)
        det = viterbi_stance(tr['L'], tr['R'])
        if det is None:
            continue
        ideal = solve(tr['L'], tr['R'], {f: {i: bool(stc[f][i]) for i in range(90)}
                                         for f in ('L', 'R')}, ZA)
        got = solve(tr['L'], tr['R'], det, ZA)
        for i in range(10, 80):
            if i in ideal:
                bi.append(ideal[i][1] - truth[i][1])
            if i in got:
                bv.append(got[i][1] - truth[i][1])
            gl, sl = ray_params(tr['L'][i][0] / VID_W, tr['L'][i][1] / VID_H)
            gr, sr = ray_params(tr['R'][i][0] / VID_W, tr['R'][i][1] / VID_H)
            bn.append(((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2 - truth[i][1])
    print('%-26s %+12.3f %+12.3f %+12.3f' % (label, q(bn, .5), q(bi, .5), q(bv, .5)))

print('（b）真实数据：v3 脚点与「两踝各自投地面（z=踝高）」的口径对比')
dl, dr, dm = [], [], []
for ch in chains:
    for o in ch['seq']:
        gl = reading(o['L'][0], o['L'][1], ZA)
        gr = reading(o['R'][0], o['R'][1], ZA)
        if not all(map(math.isfinite, (gl[1], gr[1], o['gf'][1]))):
            continue
        dm.append(o['gf'][1] - (gl[1] + gr[1]) / 2)
        dl.append(o['gf'][1] - max(gl[1], gr[1]))
        dr.append(o['gf'][1] - min(gl[1], gr[1]))
print('v3_Y − 两踝均值：中位 %+.3f m' % q(dm, .5))
print('v3_Y − 较远那只踝：中位 %+.3f m' % q(dl, .5))
print('v3_Y − 较近那只踝：中位 %+.3f m' % q(dr, .5))
print('→ 若 v3 明显偏向「较近那只踝」，说明 v3 事实上锚在近脚，而 B̂ 取两脚中点，')
print('  两者差是**定义差异**（B̂ 才是「人的地面位置」，v3 是「近脚位置」）。')

for ch, det, mid, v3 in res_all:
    hit = [o['i'] for o in ch['seq']
           if abs(o['t'] - 11.767) < 1e-6 or abs(o['t'] - 11.800) < 1e-6]
    if len(hit) < 2:
        continue
    print('链（首帧 t=%.2f）' % ch['seq'][0]['t'])
    for i in sorted(hit):
        o = [x for x in ch['seq'] if x['i'] == i][0]
        print('  帧 %d t=%.3f  L=(%.1f,%.1f) R=(%.1f,%.1f)  v3Y=%.3f  支撑 L=%s R=%s  B̂Y=%s'
              % (i, o['t'], o['L'][0], o['L'][1], o['R'][0], o['R'][1], o['gf'][1],
                 det['L'].get(i), det['R'].get(i),
                 ('%.3f' % mid[i][1]) if i in mid else 'n/a'))
