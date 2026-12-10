# 只读实验（第三轮）：分支 B 的双脚腾空判据 + 修正测量口径。
#
# 第二轮（_t_ab2.py）结论：
#   ✓ AIR_COST 降到 0.5 有效（走步 0.150→0.112、小步跑 0.195→0.072、交叉步 0.268→0.157）
#   ✓ MINRUN=5 有效（五场景均值 0.551→0.467）
#   ✗ **髋邻近度线索是错的**（λ 越大越差，召回 89.7%→7.9%）：支撑脚不一定在身体正下方
#     （蹬步/弓步时支撑脚在身后）⇒ 已排除
#   ✗ 修兜底（速度外推）几乎无效（0.551→0.544）⇒ 上一轮「锚点验证负效果」的原因不是兜底，
#     而是**减少锚点本身有害**
#   ✗ 精确率所有尝试都停在 39~41% ⇒ 信噪比硬上限
#   ✗ **我的测量有 bug**：跳跃场景的误差取了全时段中位，被非腾空帧稀释，naive 看起来反而更好
#
# 本轮：① 误差只在**腾空帧**上测；② 新判据「双脚同时升/同时降」= 腾空签名。
#
# 不改 index.html / app_server.py，不碰 8766。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_320'
ZA, ZC = 0.08, 0.80
SIG_KP = 2.5
SIG_STILL = SIG_KP * math.sqrt(2)
G0 = 9.81
MAX_EXTRAP = 12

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


STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]


def _emit(d, swing, sig_swing):
    s = sig_swing if swing else SIG_STILL
    return -0.5 * (d / s) ** 2 - math.log(s)


def _trans_cost(a, b, air, sw):
    c = 0.0
    if a != b:
        c += sw
    if sum(a) == 2:
        c += air
    if sum(b) == 2:
        c += air
    return c


def viterbi_stance(trL, trR, cfg):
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
    n, S = len(seq), len(STATES)
    cost = np.zeros((n, S)); back = np.zeros((n, S), int)
    for k, i in enumerate(seq):
        e = [_emit(dL[i], s[0], cfg['SIG_SWING']) + _emit(dR[i], s[1], cfg['SIG_SWING'])
             for s in STATES]
        if k == 0:
            cost[k] = e
            continue
        for j in range(S):
            cand = [cost[k - 1][m] - _trans_cost(STATES[m], STATES[j], cfg['AIR_COST'],
                                                 cfg['SWITCH_COST']) for m in range(S)]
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
    for f in ('L', 'R'):
        cur = []
        for i in sorted(out[f]):
            if out[f][i]:
                cur.append(i)
            else:
                if 0 < len(cur) < cfg['MINRUN']:
                    for j in cur:
                        out[f][j] = False
                cur = []
        if 0 < len(cur) < cfg['MINRUN']:
            for j in cur:
                out[f][j] = False
    return out


def co_rise_mask(trL, trR, thr, minrun):
    """双脚腾空签名：两踝**竖直位移同号且都超阈值**，连续 ≥minrun 帧。
    走步时一只脚升、另一只脚不动 ⇒ 不会触发。"""
    idx = sorted(set(trL) & set(trR))
    flag = {}
    for a, b in zip(idx, idx[1:]):
        if b - a != 1:
            continue
        vl = trL[b][1] - trL[a][1]
        vr = trR[b][1] - trR[a][1]
        flag[b] = (vl * vr > 0) and abs(vl) > thr and abs(vr) > thr
    out, cur = {}, []
    for i in sorted(flag):
        if flag[i]:
            cur.append(i)
        else:
            if len(cur) >= minrun:
                for j in cur:
                    out[j] = True
            cur = []
    if len(cur) >= minrun:
        for j in cur:
            out[j] = True
    return out


def build_anchors(tr, flags):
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
        pts = [reading(tr[i][0], tr[i][1], ZA) for i in range(i0, i1 + 1) if i in tr]
        pts = [p for p in pts if all(map(math.isfinite, p))]
        if not pts:
            continue
        anc.append((i0, i1, float(np.median([p[0] for p in pts])),
                    float(np.median([p[1] for p in pts]))))
    return anc


def solve(trL, trR, stc):
    pos, anc_all = {}, {}
    for f, tr in (('L', trL), ('R', trR)):
        anc = build_anchors(tr, stc[f])
        anc_all[f] = anc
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
                a = pv[-1]
                if len(pv) >= 2:
                    a2 = pv[-2]
                    dt = max(1, a[1] - a2[1])
                    k = min(i - a[1], MAX_EXTRAP)
                    pf[i] = (a[2] + (a[2] - a2[2]) / dt * k, a[3] + (a[3] - a2[3]) / dt * k)
                else:
                    pf[i] = (a[2], a[3])
            elif nx:
                b = nx[0]
                if len(nx) >= 2:
                    b2 = nx[1]
                    dt = max(1, b2[0] - b[0])
                    k = min(b[0] - i, MAX_EXTRAP)
                    pf[i] = (b[2] - (b2[2] - b[2]) / dt * k, b[3] - (b2[3] - b[3]) / dt * k)
                else:
                    pf[i] = (b[2], b[3])
        pos[f] = pf
    out = {}
    if 'L' in pos and 'R' in pos:
        for i in set(pos['L']) & set(pos['R']):
            out[i] = ((pos['L'][i][0] + pos['R'][i][0]) / 2, (pos['L'][i][1] + pos['R'][i][1]) / 2)
    return out, anc_all


def air_segments(det):
    idx = sorted(set(det['L']) & set(det['R']))
    segs, cur = [], []
    for i in idx:
        if (not det['L'][i]) and (not det['R'][i]):
            cur.append(i)
        else:
            if cur:
                segs.append((cur[0], cur[-1])); cur = []
    if cur:
        segs.append((cur[0], cur[-1]))
    return segs


# ---------------- 仿真 ----------------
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


def sim_jump(n, fps, X0, Y0, vx, vy, t_take, T, z_a, noise_px):
    t = np.arange(n) / fps
    feet, stc = {}, {}
    for f, dx in (('L', -0.12), ('R', 0.12)):
        Pm = np.zeros((n, 2)); Z = np.zeros(n); S = np.zeros(n, bool)
        for i, ti in enumerate(t):
            if ti < t_take:
                Pm[i] = (X0 + dx, Y0); Z[i] = z_a; S[i] = True
            elif ti <= t_take + T:
                tau = ti - t_take
                Pm[i] = (X0 + dx + vx * tau, Y0 + vy * tau)
                Z[i] = z_a + 0.5 * G0 * tau * (T - tau)
                S[i] = False
            else:
                Pm[i] = (X0 + dx + vx * T, Y0 + vy * T); Z[i] = z_a; S[i] = True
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


BASE = dict(SIG_SWING=18.0, AIR_COST=0.5, SWITCH_COST=2.2, MINRUN=5)

print('=== §1 修正测量口径：误差只在**腾空帧**上测（真弹道跳跃）===')
print('上一轮取全时段中位，被非腾空帧稀释 ⇒ naive 看起来反而更好，那个对比不成立。')
print('%-24s %8s %10s %10s %10s %10s'
      % ('腾空 T / 噪声', '腾空帧', 'naive', 'Viterbi', '+同升判据', '理想标记'))
for T, X0, Y0, lab in ((0.20, 3.05, 9.0, '0.20s'), (0.27, 3.05, 9.0, '0.27s'),
                       (0.33, 3.05, 12.6, '0.33s远端')):
    for sig in (1.0, 2.5):
        en, ev, ec, ei = [], [], [], []
        for _ in range(20):
            truth, feet, stc, tr = sim_jump(90, 30.0, X0, Y0, 0.4, 1.2, 1.5, T, ZA, sig)
            det = viterbi_stance(tr['L'], tr['R'], BASE)
            if det is None:
                continue
            co = co_rise_mask(tr['L'], tr['R'], 1.5, 3)
            det2 = {f: {i: (det[f][i] and not co.get(i, False)) for i in det[f]} for f in ('L', 'R')}
            mid_v, _ = solve(tr['L'], tr['R'], det)
            mid_c, _ = solve(tr['L'], tr['R'], det2)
            mid_i, _ = solve(tr['L'], tr['R'], {f: {i: bool(stc[f][i]) for i in range(90)}
                                                for f in ('L', 'R')})
            for i in range(10, 80):
                if bool(stc['L'][i]) or bool(stc['R'][i]):
                    continue                       # 只看腾空帧
                gl, sl = ray_params(tr['L'][i][0] / VID_W, tr['L'][i][1] / VID_H)
                gr, sr = ray_params(tr['R'][i][0] / VID_W, tr['R'][i][1] / VID_H)
                en.append(abs(((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2 - truth[i][1]))
                if i in mid_v:
                    ev.append(abs(mid_v[i][1] - truth[i][1]))
                if i in mid_c:
                    ec.append(abs(mid_c[i][1] - truth[i][1]))
                if i in mid_i:
                    ei.append(abs(mid_i[i][1] - truth[i][1]))
        print('%-24s %8d %10.3f %10.3f %10.3f %10.3f'
              % ('%s σ=%.1f' % (lab, sig), len(en), q(en, .5), q(ev, .5), q(ec, .5), q(ei, .5)))
print('→ 腾空帧上 naive 应明显差（两脚都抬高却被当成踩地）；理想标记应最好。')

print('\n=== §2 「双脚同升」判据对走步/跑步的误伤（必须不伤主流步态）===')
print('%-22s %10s %10s %10s %10s' % ('场景', '同升触发帧', '真腾空帧', '误伤率', 'B̂ ΔY 变化'))
SCENES = (
    ('走步', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
    ('小步跑', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
    ('交叉步', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
    ('垫步', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
)
for thr in (1.5, 2.5):
    print('-- 阈值 %.1f px/帧 --' % thr)
    for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in SCENES:
        trig = trueair = tot = 0
        e0, e1 = [], []
        for _ in range(12):
            truth, feet, stc, tr = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw, X0, Y0, ZA, 2.5)
            det = viterbi_stance(tr['L'], tr['R'], BASE)
            if det is None:
                continue
            co = co_rise_mask(tr['L'], tr['R'], thr, 3)
            det2 = {f: {i: (det[f][i] and not co.get(i, False)) for i in det[f]} for f in ('L', 'R')}
            m0, _ = solve(tr['L'], tr['R'], det)
            m1, _ = solve(tr['L'], tr['R'], det2)
            for i in range(10, 80):
                tot += 1
                air = (not bool(stc['L'][i])) and (not bool(stc['R'][i]))
                if air:
                    trueair += 1
                if co.get(i, False):
                    trig += 1
                if i in m0:
                    e0.append(abs(m0[i][1] - truth[i][1]))
                if i in m1:
                    e1.append(abs(m1[i][1] - truth[i][1]))
        print('%-22s %10d %10d %9.1f%% %10s'
              % (label, trig, trueair, pct(trig, tot),
                 '%.3f→%.3f' % (q(e0, .5), q(e1, .5))))

print('\n=== §3 真实数据：同升判据触发情况 ===')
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
for i, row_ in enumerate(rows):
    t, boxes = row_[0], (row_[1] or [])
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
        bst, bd = None, 1e9
        for ch in active:
            if id(ch) in matched or i - ch['last'] > 3:
                continue
            po = ch['o']
            dd = math.hypot(o['hx'] - po['hx'], o['hy'] - po['hy'])
            if dd > 60 or not (0.6 <= (o['bh'] + 1) / (po['bh'] + 1) <= 1.6):
                continue
            if dd < bd:
                bst, bd = ch, dd
        if bst is None:
            ch = {'o': o, 'last': i, 'seq': []}
            chains.append(ch)
        else:
            ch = bst
        ch['o'], ch['last'] = o, i
        ch['seq'].append(o)
        matched.add(id(ch))
        nxt.append(ch)
    for ch in active:
        if id(ch) not in matched and i - ch['last'] <= 3:
            nxt.append(ch)
    active = nxt
chains = [c for c in chains if len(c['seq']) >= 12]

for thr in (1.5, 2.5, 3.5):
    trig = tot = 0
    segs = []
    for ch in chains:
        trL = {o['i']: o['L'] for o in ch['seq']}
        trR = {o['i']: o['R'] for o in ch['seq']}
        co = co_rise_mask(trL, trR, thr, 3)
        tot += len(set(trL) & set(trR))
        trig += len(co)
        if co:
            cur = []
            for i in sorted(co):
                if cur and i == cur[-1] + 1:
                    cur.append(i)
                else:
                    if cur:
                        segs.append(len(cur))
                    cur = [i]
            if cur:
                segs.append(len(cur))
    print('阈值 %.1f px/帧：触发 %d 帧次（%.2f%%），%d 段，段长中位 %s 帧，最长 %s 帧'
          % (thr, trig, pct(trig, tot), len(segs), q(segs, .5) if segs else '-',
             max(segs) if segs else '-'))
print('注：真腾空 T≥0.2 s 才有意义；短触发多半是判据噪声或垫步。')
