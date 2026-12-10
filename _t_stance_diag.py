# 只读实验：分支 A 判据诊断 —— 支撑脚 vs 摆动脚 能否从图像上分开。
#
# 上一次 _t_contact.py 的自检暴露了设计缺陷：静止窗 ±2 帧（5 帧）会把
# 短支撑段（中位 7 帧、p25 4 帧）整段跨出去 → 锚点全丢 → 快速场景误差 3.3 m。
# 这里改用「窗内最大跨度」（长窗），并先量它有没有双峰。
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
print('fps %.1f，串链 %d 条' % (FPS, len(chains)))


def span_of(tr, i, W):
    """窗 [i-W, i+W] 内点集的最大两两距离（px）。"""
    pts = [tr[k] for k in range(i - W, i + W + 1) if k in tr]
    if len(pts) < 3:
        return None
    best = 0.0
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            dd = math.hypot(pts[a][0] - pts[b][0], pts[a][1] - pts[b][1])
            if dd > best:
                best = dd
    return best


print('\n=== §1 窗内最大跨度的分布（真实数据，两踝合并）===')
print('若支撑/摆动可分，分布应明显双峰：低峰=支撑（噪声），高峰=摆动（位移）')
print('%-6s %8s %8s %8s %8s %8s %8s %8s'
      % ('W(帧)', 'p10', 'p25', 'p50', 'p75', 'p90', 'p97', 'p99'))
SP = {}
for W in (2, 3, 4, 6, 8):
    v = []
    for ch in chains:
        for f in ('L', 'R'):
            tr = {o['i']: o[f] for o in ch['seq']}
            for i in sorted(tr):
                s = span_of(tr, i, W)
                if s is not None:
                    v.append(s)
    SP[W] = v
    print('%-6d %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f %8.1f'
          % (W, q(v, .10), q(v, .25), q(v, .50), q(v, .75), q(v, .90), q(v, .97), q(v, .99)))
print('单位 px（原片 1920 口径）。W=4 → 窗 9 帧 = %.0f ms' % (9 * 1000.0 / FPS))

print('\n=== §2 直方图（看双峰）W=4 ===')
v = np.array(SP[4])
edges = [0, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60, 100, 1e9]
for a, b in zip(edges, edges[1:]):
    n = int(((v >= a) & (v < b)).sum())
    bar = '#' * int(60.0 * n / len(v))
    print('  %5.0f-%-5.0f %6d %6.2f%%  %s' % (a, min(b, 999), n, pct(n, len(v)), bar))

print('\n=== §3 支撑判据的「理论可用性」：多帧累积能否压过噪声 ===')
print('支撑脚：跨度只随噪声涨（对 2W+1 个点，期望跨度 ≈ 3σ）')
print('摆动脚：跨度 ≈ 速度 × 2W 帧')
sig = 2.5
for W in (2, 4, 6):
    print('  W=%d（%d 帧）：支撑期望跨度 ≈ %.1f px' % (W, 2 * W + 1, 3 * sig))
print('  摆动脚每帧位移（px/帧）按速度与位置：')
for Yt in (3.0, 6.7, 12.6):
    u0, v0 = proj(3.05, Yt, ZA)
    u1, v1 = proj(3.05, Yt + 0.1, ZA)          # 纵深 0.1 m/帧 = 3 m/s
    u2, v2 = proj(3.05 + 0.1, Yt, ZA)          # 横向 0.1 m/帧
    print('    Y=%.1f：纵深 0.1 m/帧 → %.1f px/帧；横向 0.1 m/帧 → %.1f px/帧'
          % (Yt, math.hypot(u1 - u0, v1 - v0) * VID_W, math.hypot(u2 - u0, v2 - v0) * VID_W))
print('  另：摆动脚高度 h 会额外贡献图像位移 ≈ h × %.1f px/m（远端）'
      % abs((proj(3.05, 12.6, 0.1)[1] - proj(3.05, 12.6, 0.0)[1]) * VID_H / 0.1))

print('\n=== §4 理想检测器上限（合成自检）：假设支撑标记完美，锚定+插值本身准不准 ===')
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


def solve_ideal(tr, stc, z_a):
    """理想支撑标记 + 锚定（段内中位）+ 摆动段线性插值。"""
    pos = {}
    for f in ('L', 'R'):
        flags = {i: bool(stc[f][i]) for i in tr[f]}
        rr, cur = [], []
        for i in sorted(flags):
            if flags[i]:
                cur.append(i)
            else:
                if cur:
                    rr.append((cur[0], cur[-1])); cur = []
        if cur:
            rr.append((cur[0], cur[-1]))
        anc = []
        for (i0, i1) in rr:
            pts = [reading(tr[f][i][0], tr[f][i][1], z_a) for i in range(i0, i1 + 1) if i in tr[f]]
            anc.append((i0, i1, float(np.median([p[0] for p in pts])),
                        float(np.median([p[1] for p in pts]))))
        for i in sorted(tr[f]):
            hit = [a for a in anc if a[0] <= i <= a[1]]
            if hit:
                pos.setdefault(f, {})[i] = (hit[0][2], hit[0][3]); continue
            pv = [a for a in anc if a[1] < i]; nx = [a for a in anc if a[0] > i]
            if pv and nx:
                a, b = pv[-1], nx[0]
                w = (i - a[1]) / float(b[0] - a[1])
                pos.setdefault(f, {})[i] = (a[2] + w * (b[2] - a[2]), a[3] + w * (b[3] - a[3]))
            elif pv:
                pos.setdefault(f, {})[i] = (pv[-1][2], pv[-1][3])
            elif nx:
                pos.setdefault(f, {})[i] = (nx[0][2], nx[0][3])
    out = {}
    if 'L' in pos and 'R' in pos:
        for i in set(pos['L']) & set(pos['R']):
            out[i] = ((pos['L'][i][0] + pos['R'][i][0]) / 2, (pos['L'][i][1] + pos['R'][i][1]) / 2)
    return out


print('%-30s %6s %10s %10s %10s' % ('场景', 'σpx', 'naive ΔY', '理想B̂ ΔY', '样本'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in (
        ('走步 1.5 m/s（双支撑）', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
        ('小步跑 3 m/s', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
        ('交叉步 3.5 m/s 远端', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
        ('垫步（0.06 s 腾空）', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
        ('双脚跳（0.25 s 腾空）', (0.2, 1.0, 0.45, 0.40, 0.30, 3.05, 9.0))):
    for sig in (1.0, 2.5):
        en, ei = [], []
        for _ in range(20):
            truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, sig)
            mid = solve_ideal(tr, stc, ZA)
            for i in range(10, 80):
                if i not in mid:
                    continue
                ei.append(abs(mid[i][1] - truth[i][1]))
                gl, sl = ray_params(tr['L'][i][0] / VID_W, tr['L'][i][1] / VID_H)
                gr, sr = ray_params(tr['R'][i][0] / VID_W, tr['R'][i][1] / VID_H)
                en.append(abs(((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2 - truth[i][1]))
        print('%-30s %6s %10.3f %10.3f %10d'
              % (label, '%.1f' % sig, q(en, .5), q(ei, .5), len(ei)))
print('→ 这一栏是分支 A 的**上限**：判据若能逼近理想标记，方法就成立。')

print('\n=== §5 实际判据 vs 理想标记（同一批合成数据，W=4，阈值扫描）===')
print('%-30s %8s %10s %10s %10s' % ('场景', '阈值px', '召回', '精确', 'B̂ ΔY'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in (
        ('小步跑 3 m/s', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
        ('交叉步 3.5 m/s 远端', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5))):
    for thr in (8.0, 12.0, 16.0):
        tp = fp = fn = 0
        e = []
        for _ in range(15):
            truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, 2.5)
            det = {}
            for f in ('L', 'R'):
                for i in sorted(tr[f]):
                    s = span_of(tr[f], i, 4)
                    det.setdefault(f, {})[i] = (s is not None and s < thr)
            for f in ('L', 'R'):
                for i in det[f]:
                    if i < 10 or i > 80:
                        continue
                    gt = bool(stc[f][i]); pr = det[f][i]
                    tp += int(gt and pr); fp += int((not gt) and pr); fn += int(gt and not pr)
            # 用检测标记跑锚定+插值
            mid = solve_ideal(tr, {f: {i: det[f][i] for i in det[f]} for f in ('L', 'R')}, ZA)
            for i in range(10, 80):
                if i in mid:
                    e.append(abs(mid[i][1] - truth[i][1]))
        print('%-30s %8s %9.1f%% %9.1f%% %10.3f'
              % (label, '%.0f' % thr, pct(tp, tp + fn), pct(tp, tp + fp), q(e, .5)))
print('召回=真支撑被判为支撑；精确=判为支撑里真是支撑的比例。')

print('\n=== §6 双通道判据：支撑脚 = 跨度较小的那只脚（利用「总有一只脚踩地」）===')
print('%-30s %8s %10s %10s %10s %10s' % ('场景', '阈值px', '召回', '精确', 'B̂ ΔY', 'naive ΔY'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in (
        ('走步 1.5 m/s（双支撑）', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
        ('小步跑 3 m/s', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
        ('交叉步 3.5 m/s 远端', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
        ('垫步（0.06 s 腾空）', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
        ('双脚跳（0.25 s 腾空）', (0.2, 1.0, 0.45, 0.40, 0.30, 3.05, 9.0))):
    for thr in (10.0, 14.0):
        tp = fp = fn = 0
        e, en = [], []
        for _ in range(15):
            truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, 2.5)
            sp = {f: {i: span_of(tr[f], i, 4) for i in sorted(tr[f])} for f in ('L', 'R')}
            det = {'L': {}, 'R': {}}
            for i in sorted(tr['L']):
                a, b = sp['L'].get(i), sp['R'].get(i)
                if a is None or b is None:
                    det['L'][i] = False; det['R'][i] = False
                    continue
                lo, hi = (('L', a), ('R', b)) if a <= b else (('R', b), ('L', a))
                det[lo[0]][i] = lo[1] < thr
                det[hi[0]][i] = hi[1] < thr and hi[1] < 1.5 * lo[1]
            for f in ('L', 'R'):
                for i in det[f]:
                    if i < 10 or i > 80:
                        continue
                    gt = bool(stc[f][i]); pr = det[f][i]
                    tp += int(gt and pr); fp += int((not gt) and pr); fn += int(gt and not pr)
            mid = solve_ideal(tr, det, ZA)
            for i in range(10, 80):
                if i in mid:
                    e.append(abs(mid[i][1] - truth[i][1]))
                gl, sl = ray_params(tr['L'][i][0] / VID_W, tr['L'][i][1] / VID_H)
                gr, sr = ray_params(tr['R'][i][0] / VID_W, tr['R'][i][1] / VID_H)
                en.append(abs(((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2 - truth[i][1]))
        print('%-30s %8s %9.1f%% %9.1f%% %10.3f %10.3f'
              % (label, '%.0f' % thr, pct(tp, tp + fn), pct(tp, tp + fp), q(e, .5), q(en, .5)))

print('\n=== §7 真实数据上的支撑覆盖率（双通道判据，W=4）===')
print('%-10s %12s %12s %12s %12s' % ('阈值px', '≥1脚支撑', '双脚支撑', '无支撑', '支撑段数'))
for thr in (8.0, 10.0, 12.0, 14.0, 18.0):
    n1 = n2 = n0 = tot = nseg = 0
    for ch in chains:
        trL = {o['i']: o['L'] for o in ch['seq']}
        trR = {o['i']: o['R'] for o in ch['seq']}
        spL = {i: span_of(trL, i, 4) for i in sorted(trL)}
        spR = {i: span_of(trR, i, 4) for i in sorted(trR)}
        det = {'L': {}, 'R': {}}
        for i in sorted(trL):
            a, b = spL.get(i), spR.get(i)
            if a is None or b is None:
                continue
            lo, hi = (('L', a), ('R', b)) if a <= b else (('R', b), ('L', a))
            det[lo[0]][i] = lo[1] < thr
            det[hi[0]][i] = hi[1] < thr and hi[1] < 1.5 * lo[1]
        for f, dd in (('L', det['L']), ('R', det['R'])):
            cur = []
            for i in sorted(dd):
                if dd[i]:
                    cur.append(i)
                else:
                    if len(cur) >= 3:
                        nseg += 1
                    cur = []
            if len(cur) >= 3:
                nseg += 1
        for i in set(det['L']) & set(det['R']):
            tot += 1
            k = int(det['L'][i]) + int(det['R'][i])
            if k == 2:
                n2 += 1
            elif k == 1:
                n1 += 1
            else:
                n0 += 1
    print('%-10s %11.2f%% %11.2f%% %11.2f%% %12d'
          % ('%.0f' % thr, pct(n1 + n2, tot), pct(n2, tot), pct(n0, tot), nseg))
print('「无支撑」= 真腾空/垫步 + 判据漏检；这是分支 B 需要接管的部分。')
