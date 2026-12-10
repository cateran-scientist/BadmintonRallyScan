# 只读实验：分支 A —— 支撑脚锚定 + 摆动段插值，估计「人」的地面轨迹 B。
#
# 物理依据（用户给的模型 + PhysCap/Rempe 接触线、Volley3D 2026）：
#   业余球员大部分时间至少一只脚踩在地上。踩地那只脚在**图像上静止**，
#   且高度恒为踝高 z_a ⇒ 它的地面位置由单应**唯一确定，无歧义**。
#   摆动脚高度未知（读数被放大 ~10 倍），但它的地面位置可以在
#   「离地锚点 → 落地锚点」之间线性插值。
#
# 判据全部只用**图像空间静止**，与 z_a、与单应都无关 ⇒ 不需要先验、不需要调参到场景。
# 副产品：摆动脚的高度可反解（z = (Y插值 − G0)/S），可与仿真真值对照。
#
# 不改 index.html / app_server.py，不碰 8766。数据只用第二步 ylp640_320。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_320'
ZA = 0.08          # 踝关节离地高度（m）
K = 2              # 静止窗半宽（帧）→ 5 帧 ≈ 167 ms
MINRUN = 3         # 最短支撑段（帧）
T_STILL = 3.0      # 静止阈值（px，窗内离中位数的最大偏离）

# ---------------- 标定 → 相机（与 _t_ballistic 同） ----------------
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
    """图像像素 (u,v) 处、高度 z 的点的地面读数 (X, Y)。对 z 仿射。"""
    g, s = ray_params(u / VID_W, v / VID_H)
    return g + z * s


print('相机中心 C = (%.2f, %.2f, %.2f) m' % (C[0], C[1], C[2]))


def q(v, p):
    v = sorted(x for x in v if x is not None and math.isfinite(x))
    return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')


def mad_std(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if len(v) < 3:
        return float('nan')
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def pct(a, b):
    return 100.0 * a / b if b else float('nan')


# ---------------- 估计器（真实数据与合成数据共用） ----------------
def runs_of(flags):
    """flags: dict i->bool。返回 [(i0, i1)] 连续段。"""
    out, cur = [], []
    for i in sorted(flags):
        if flags[i]:
            if cur and i == cur[-1] + 1:
                cur.append(i)
            else:
                if len(cur) >= MINRUN:
                    out.append((cur[0], cur[-1]))
                cur = [i]
        else:
            if len(cur) >= MINRUN:
                out.append((cur[0], cur[-1]))
            cur = []
    if len(cur) >= MINRUN:
        out.append((cur[0], cur[-1]))
    return out


def estimate(trL, trR, z_a, T_still=T_STILL):
    """trL/trR: {帧号: (u, v)}（原片像素）。
    返回 per-frame dict：L/R 的地面位置、支撑标记、摆动脚反解高度。"""
    res = {}
    info = {}
    for f, tr in (('L', trL), ('R', trR)):
        idx = sorted(tr)
        dev, still = {}, {}
        for i in idx:
            win = [tr[k] for k in idx if abs(k - i) <= K]
            if len(win) < 3:
                continue
            mu = float(np.median([w[0] for w in win]))
            mv = float(np.median([w[1] for w in win]))
            d = max(math.hypot(w[0] - mu, w[1] - mv) for w in win)
            dev[i] = d
            still[i] = d < T_still
        rr = runs_of(still)
        anchors = []
        for (i0, i1) in rr:
            pts = [reading(tr[i][0], tr[i][1], z_a) for i in range(i0, i1 + 1) if i in tr]
            pts = [p for p in pts if all(map(math.isfinite, p))]
            if not pts:
                continue
            anchors.append((i0, i1, float(np.median([p[0] for p in pts])),
                           float(np.median([p[1] for p in pts]))))
        pos, zs, src = {}, {}, {}
        for i in idx:
            g, s = ray_params(tr[i][0] / VID_W, tr[i][1] / VID_H)
            hit = [a for a in anchors if a[0] <= i <= a[1]]
            if hit:
                a = hit[0]
                pos[i] = (a[2], a[3]); src[i] = 'anchor'
                zs[i] = z_a
                continue
            prev = [a for a in anchors if a[1] < i]
            nxt = [a for a in anchors if a[0] > i]
            if prev and nxt:
                a, b = prev[-1], nxt[0]
                w = (i - a[1]) / float(b[0] - a[1])
                X = a[2] + w * (b[2] - a[2]); Y = a[3] + w * (b[3] - a[3])
                src[i] = 'interp'
            elif prev:
                X, Y = prev[-1][2], prev[-1][3]; src[i] = 'extrap'
            elif nxt:
                X, Y = nxt[0][2], nxt[0][3]; src[i] = 'extrap'
            else:
                continue
            pos[i] = (X, Y)
            zs[i] = (Y - g[1]) / s[1] if abs(s[1]) > 1e-9 else float('nan')
        info[f] = dict(dev=dev, still=still, anchors=anchors, pos=pos, zs=zs, src=src)
    for i in sorted(set(info['L']['pos']) & set(info['R']['pos'])):
        pl, pr = info['L']['pos'][i], info['R']['pos'][i]
        sl, sr = info['L']['still'].get(i, False), info['R']['still'].get(i, False)
        if sl and sr:
            sup = ((pl[0] + pr[0]) / 2, (pl[1] + pr[1]) / 2)
        elif sl:
            sup = pl
        elif sr:
            sup = pr
        else:
            sup = ((pl[0] + pr[0]) / 2, (pl[1] + pr[1]) / 2)
        res[i] = dict(mid=((pl[0] + pr[0]) / 2, (pl[1] + pr[1]) / 2), sup=sup,
                      sl=sl, sr=sr, zl=info['L']['zs'].get(i), zr=info['R']['zs'].get(i),
                      srcl=info['L']['src'].get(i), srcr=info['R']['src'].get(i))
    return res, info


# ---------------- 数据 ----------------
d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows = d['people'][VAR]
FPS = d.get('fps') or (1.0 / (rows[1][0] - rows[0][0]))
print('fps = %.3f，帧数 %d，t = %.2f ~ %.2f s' % (FPS, len(rows), rows[0][0], rows[-1][0]))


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
print('串链 %d 条，最长 %d 帧' % (len(chains), max((len(c['seq']) for c in chains), default=0)))

# ---------------- §1 踝关键点噪声底 ----------------
print('\n=== §1 踝关键点图像噪声底（px，二阶差分 MAD）===')
nu, nv, nd = [], [], []
for ch in chains:
    for key in ('L', 'R'):
        seq = [o[key] for o in ch['seq']]
        if len(seq) < 8:
            continue
        u = np.array([s[0] for s in seq]); v = np.array([s[1] for s in seq])
        nu.append(mad_std(np.diff(u, 2))); nv.append(mad_std(np.diff(v, 2)))
        dd = np.hypot(np.diff(u), np.diff(v))
        nd.append(float(np.median(dd)))
print('水平 u：中位 %.2f px   竖直 v：中位 %.2f px   帧间位移中位 %.2f px'
      % (q(nu, .5), q(nv, .5), q(nd, .5)))
print('→ 静止阈值 T_STILL = %.1f px 相当于噪声底的 %.1f 倍（竖直）'
      % (T_STILL, T_STILL / max(q(nv, .5), 1e-6)))

# ---------------- §2 支撑检测覆盖率 ----------------
print('\n=== §2 支撑检测：阈值扫描（静止判据只看图像）===')
print('%-8s %10s %10s %10s %10s' % ('T_still', '≥1脚支撑', '双脚支撑', '无支撑', '锚点段数'))
for T in (2.0, 3.0, 4.0, 6.0):
    n1 = n2 = n0 = tot = 0
    nseg = 0
    for ch in chains:
        trL = {o['i']: o['L'] for o in ch['seq']}
        trR = {o['i']: o['R'] for o in ch['seq']}
        res, info = estimate(trL, trR, ZA, T)
        nseg += len(info['L']['anchors']) + len(info['R']['anchors'])
        for i, r in res.items():
            tot += 1
            k = int(r['sl']) + int(r['sr'])
            if k == 2:
                n2 += 1
            elif k == 1:
                n1 += 1
            else:
                n0 += 1
    print('%-8s %9.2f%% %9.2f%% %9.2f%% %10d'
          % ('%.1f px' % T, pct(n1 + n2, tot), pct(n2, tot), pct(n0, tot), nseg))
print('（无支撑 = 双脚同时在动 = 腾空/垫步或检测噪声；分支 B 的用武之地）')

# ---------------- §3 主估计 + §4 速度合理性 ----------------
allres = []
for ci, ch in enumerate(chains):
    trL = {o['i']: o['L'] for o in ch['seq']}
    trR = {o['i']: o['R'] for o in ch['seq']}
    res, info = estimate(trL, trR, ZA)
    v3 = {o['i']: o['gf'] for o in ch['seq']}
    allres.append((ci, ch, res, info, v3))

print('\n=== §3 支撑段统计（真实数据）===')
seglen, segj = [], []
for ci, ch, res, info, v3 in allres:
    for f in ('L', 'R'):
        for (i0, i1, X, Y) in info[f]['anchors']:
            seglen.append(i1 - i0 + 1)
            # 段内地面读数离散度（锚点精度）
            tr = {o['i']: o[f] for o in ch['seq']}
            ys = [reading(tr[i][0], tr[i][1], ZA)[1] for i in range(i0, i1 + 1) if i in tr]
            segj.append(mad_std(ys))
print('支撑段 %d 个；段长中位 %d 帧（%.0f ms），p25 %d，p75 %d'
      % (len(seglen), q(seglen, .5), q(seglen, .5) * 1000.0 / FPS, q(seglen, .25), q(seglen, .75)))
print('段内地面读数离散度（MAD）：中位 %.3f m，p90 %.3f m  ← 锚点精度'
      % (q(segj, .5), q(segj, .9)))

print('\n=== §4 速度合理性：纵深 vs 横向 超限率（每帧位移）===')
print('%-22s %12s %12s %12s %12s' % (('估计量', 'ΔY>0.40', 'ΔY>0.60', 'ΔX>0.40', '样本')))
for name, pick in (('v3 脚点（现状）', 'v3'), ('B̂ 中点（两脚）', 'mid'), ('B̂ 支撑脚', 'sup')):
    dY, dX = [], []
    for ci, ch, res, info, v3 in allres:
        if pick == 'v3':
            seq = [(o['i'], o['gf']) for o in ch['seq']]
        else:
            seq = [(i, res[i][pick]) for i in sorted(res)]
        for (a, pa), (b, pb) in zip(seq, seq[1:]):
            if b - a != 1:
                continue
            dX.append(abs(pb[0] - pa[0])); dY.append(abs(pb[1] - pa[1]))
    print('%-22s %11.3f%% %11.3f%% %11.3f%% %12d'
          % (name, pct(sum(1 for x in dY if x > .40), len(dY)),
             pct(sum(1 for x in dY if x > .60), len(dY)),
             pct(sum(1 for x in dX if x > .40), len(dX)), len(dY)))
print('现状 v3 的纵深/横向超限比应远大于 1（竖直污染）；修好后应接近 1。')

# ---------------- §5 353 / 354 那例 ----------------
print('\n=== §5 353→354（t=11.767→11.800）那例 ===')
for ci, ch, res, info, v3 in allres:
    idxs = [o['i'] for o in ch['seq']]
    hit = [i for i in idxs if abs(rows[i][0] - 11.767) < 1e-6 or abs(rows[i][0] - 11.800) < 1e-6]
    if len(hit) < 2:
        continue
    print('链 %d' % ci)
    for i in sorted(hit):
        o = [x for x in ch['seq'] if x['i'] == i][0]
        r = res.get(i)
        print('  帧 %d  t=%.3f  L=(%.1f,%.1f) R=(%.1f,%.1f)  v3脚点Y=%.3f'
              % (i, o['t'], o['L'][0], o['L'][1], o['R'][0], o['R'][1], o['gf'][1]))
        if r:
            print('        支撑 L=%s R=%s   B̂mid Y=%.3f  B̂sup Y=%.3f  zL=%+.3f zR=%+.3f  (%s/%s)'
                  % (r['sl'], r['sr'], r['mid'][1], r['sup'][1], r['zl'], r['zr'],
                     r['srcl'], r['srcr']))

# ---------------- §6 合成自检 ----------------
print('\n=== §6 合成自检：已知真值的步态（含摆动脚高度） ===')
rng = np.random.default_rng(11)


def sim_gait(n, fps, vx, vy, step_T, duty, h_sw, X0, Y0, z_a, noise_px):
    T = n / fps
    t = np.arange(n) / fps
    stance = duty * step_T
    nsteps = int(T / step_T) + 4
    tk = [k * step_T for k in range(nsteps)]
    spot = [np.array([X0 + vx * min(tt + stance / 2, T), Y0 + vy * min(tt + stance / 2, T)])
            for tt in tk]
    feet = {}
    for f, off in (('L', 0), ('R', 1)):
        ks = [k for k in range(nsteps) if k % 2 == off]
        P = np.zeros((n, 2)); Z = np.zeros(n)
        for i, ti in enumerate(t):
            cur = [k for k in ks if tk[k] <= ti]
            if not cur:
                P[i] = spot[ks[0]]; Z[i] = z_a
                continue
            k = cur[-1]
            if ti <= tk[k] + stance:
                P[i] = spot[k]; Z[i] = z_a
            else:
                k2 = k + 2
                if k2 not in ks:
                    P[i] = spot[k]; Z[i] = z_a
                    continue
                s = (ti - tk[k] - stance) / (tk[k2] - tk[k] - stance)
                s = min(max(s, 0.0), 1.0)
                P[i] = spot[k] + s * (spot[k2] - spot[k])
                Z[i] = z_a + h_sw * math.sin(math.pi * s)
        feet[f] = (P, Z)
    truth = (feet['L'][0] + feet['R'][0]) / 2
    trL, trR = {}, {}
    for i in range(n):
        for f, tr in (('L', trL), ('R', trR)):
            X, Y = feet[f][0][i]; z = feet[f][1][i]
            u, v = proj(X, Y, z)
            u = u * VID_W + rng.normal(0, noise_px)
            v = v * VID_H + rng.normal(0, noise_px)
            tr[i] = (u, v)
    return truth, feet, trL, trR


print('%-34s %6s %10s %10s %10s %10s' % ('场景', 'σpx', 'naive ΔY', 'B̂mid ΔY', 'B̂sup ΔY', 'z误差'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in (
        ('走步 1.5m/s，双支撑', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
        ('小步跑 3m/s', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
        ('交叉步 3.5m/s 远端', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
        ('垫步（含 0.06s 腾空）', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
        ('双脚跳 0.25s 腾空', (0.2, 1.0, 0.45, 0.40, 0.30, 3.05, 9.0))):
    for sig in (1.0, 2.0):
        errs = {'naive': [], 'mid': [], 'sup': [], 'z': []}
        for _ in range(30):
            truth, feet, trL, trR = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw,
                                             X0, Y0, ZA, sig)
            res, info = estimate(trL, trR, ZA)
            for i in range(10, 80):
                if i not in res:
                    continue
                errs['mid'].append(abs(res[i]['mid'][1] - truth[i][1]))
                errs['sup'].append(abs(res[i]['sup'][1] - truth[i][1]))
                gl, sl = ray_params(trL[i][0] / VID_W, trL[i][1] / VID_H)
                gr, sr = ray_params(trR[i][0] / VID_W, trR[i][1] / VID_H)
                nv_ = ((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2
                errs['naive'].append(abs(nv_ - truth[i][1]))
                zt = feet['L'][1][i]
                if not (res[i]['sl'] and res[i]['sr']):
                    errs['z'].append(abs((res[i]['zl'] if not res[i]['sl'] else res[i]['zr']) - zt))
        print('%-34s %6s %10.3f %10.3f %10.3f %10.3f'
              % (label, '%.1f' % sig, q(errs['naive'], .5), q(errs['mid'], .5),
                 q(errs['sup'], .5), q(errs['z'], .5)))
print('（naive = 两踝图像行均值直接投地面，即现状 v3 的做法；ΔY 为纵深误差中位，单位 m）')

# ---------------- §7 z_a 敏感度 ----------------
print('\n=== §7 踝高 z_a 敏感度（常数偏置，不影响帧间跳变）===')
print('%-8s %14s %14s %14s' % ('z_a', '近端 Y=3', '网前 Y=6.7', '远端 Y=12.6'))
for za in (0.04, 0.08, 0.12):
    out = []
    for Yt in (3.0, 6.7, 12.6):
        u, v = proj(3.05, Yt, 0.0)
        g0, s = ray_params(u, v)
        out.append((za - ZA) * s[1])
    print('%-8s %+14.3f %+14.3f %+14.3f' % ('%.2f m' % za, out[0], out[1], out[2]))
print('→ z_a 差 4 cm ⇒ 远端纵深偏 %.2f m。属平滑偏置，可整体标定，但需注意。'
      % abs((0.12 - 0.08) * ray_params(*proj(3.05, 12.6, 0.0))[1][1]))
