# 只读实验（第二轮）：修兜底 + 髋邻近度线索提精确率 + 分支 B 弹道仿真验证。
#
# 第一轮（_t_ab_fusion.py）的三个错误，逐一修正：
#   ① **兜底策略错**：拒掉锚点后「保持上一个锚点」，人在移动 ⇒ 误差累积
#      （走步 0.150 → 0.995 m）。改：锚点外用**速度外推**（最近两锚点定速度），并限制外推时长。
#   ② **评分 bug**：候选里没放基线，选出比基线更差的配置。改：基线进候选，指标用「五场景中位误差的均值」。
#   ③ **g_eff 验证不了**：步态仿真器的高度是 h·sin(πs)，不是弹道。改：另写**真弹道跳跃**仿真器。
#
# 精确率手段换思路：不用「拒锚点」（那只会减少锚点），而是在 Viterbi 发射里加**髋邻近度线索**——
# 支撑脚应在身体正下方，地面读数离髋读数近的那只脚更可能是支撑脚。
#   （_t_ballistic 实测：离髋读数最近的那只踝与髋差中位 0.139 m，v3 脚点 0.232 m）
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
ZC = 0.80
SIG_KP = 2.5
SIG_STILL = SIG_KP * math.sqrt(2)
G0 = 9.81
MAX_EXTRAP = 12       # 速度外推最多帧数（0.4 s），超出则保持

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


def mad_std(v):
    v = np.asarray([x for x in v if x is not None and math.isfinite(x)], float)
    if len(v) < 3:
        return float('nan')
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def pct(a, b):
    return 100.0 * a / b if b else float('nan')


CFG = dict(SIG_SWING=18.0, AIR_COST=4.0, SWITCH_COST=2.2, MINRUN=3,
           HIP_LAMBDA=0.0, HIP_SCALE=0.5, EXTRAP='hold')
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


def viterbi_stance(trL, trR, cfg, hip=None):
    idx = sorted(set(trL) & set(trR))
    if len(idx) < 4:
        return None
    dL, dR, hL, hR = {}, {}, {}, {}
    for a, b in zip(idx, idx[1:]):
        if b - a != 1:
            continue
        dL[b] = math.hypot(trL[b][0] - trL[a][0], trL[b][1] - trL[a][1])
        dR[b] = math.hypot(trR[b][0] - trR[a][0], trR[b][1] - trR[a][1])
    seq = [i for i in idx if i in dL]
    if len(seq) < 4:
        return None
    if cfg['HIP_LAMBDA'] > 0 and hip is not None:
        for i in seq:
            yh = reading(hip[i][0], hip[i][1], ZC)[1] if i in hip else None
            for f, tr, dd in (('L', trL, hL), ('R', trR, hR)):
                yf = reading(tr[i][0], tr[i][1], ZA)[1]
                dd[i] = abs(yf - yh) / cfg['HIP_SCALE'] if yh is not None and math.isfinite(yf) else 0.0
    else:
        for i in seq:
            hL[i] = hR[i] = 0.0
    n, S = len(seq), len(STATES)
    cost = np.zeros((n, S)); back = np.zeros((n, S), int)
    lam = cfg['HIP_LAMBDA']
    for k, i in enumerate(seq):
        e = []
        for s in STATES:
            v = _emit(dL[i], s[0], cfg['SIG_SWING']) + _emit(dR[i], s[1], cfg['SIG_SWING'])
            if lam > 0:
                v -= lam * ((1 - s[0]) * hL[i] + (1 - s[1]) * hR[i])
            e.append(v)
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


def solve(trL, trR, stc, cfg):
    """锚定 + 摆动段线性插值 + 锚点外**速度外推**（可切换 hold 对照）。"""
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
                if cfg['EXTRAP'] == 'vel' and len(pv) >= 2:
                    a2 = pv[-2]
                    dt = max(1, a[1] - a2[1])
                    vx = (a[2] - a2[2]) / dt; vy = (a[3] - a2[3]) / dt
                    k = min(i - a[1], MAX_EXTRAP)
                    pf[i] = (a[2] + vx * k, a[3] + vy * k)
                else:
                    pf[i] = (a[2], a[3])
            elif nx:
                b = nx[0]
                if cfg['EXTRAP'] == 'vel' and len(nx) >= 2:
                    b2 = nx[1]
                    dt = max(1, b2[0] - b[0])
                    vx = (b2[2] - b[2]) / dt; vy = (b2[3] - b[3]) / dt
                    k = min(b[0] - i, MAX_EXTRAP)
                    pf[i] = (b[2] - vx * k, b[3] - vy * k)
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


def sim_gait(n, fps, vx, vy, step_T, duty, h_sw, X0, Y0, z_a, noise_px, sig_hip=4.0):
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
    hip = {}
    for i in range(n):
        X, Y = truth[i]
        z = ZC + (feet['L'][1][i] + feet['R'][1][i]) / 2 - z_a
        u, v = proj(X, Y, z)
        hip[i] = (u * VID_W + rng.normal(0, sig_hip), v * VID_H + rng.normal(0, sig_hip))
    return truth, feet, stc, tr, hip


def sim_jump(n, fps, X0, Y0, vx, vy, t_take, T, z_a, noise_px, sig_hip=4.0):
    """**真弹道**跳跃：起跳 t_take、腾空 T、落地 t_take+T；腾空段水平匀速、
    竖直 z = z_a + ½gτ(T−τ)。落地后双脚支撑。"""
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
    hip = {}
    for i in range(n):
        X, Y = truth[i]
        z = ZC + (feet['L'][1][i] + feet['R'][1][i]) / 2 - z_a
        u, v = proj(X, Y, z)
        hip[i] = (u * VID_W + rng.normal(0, sig_hip), v * VID_H + rng.normal(0, sig_hip))
    return truth, feet, stc, tr, hip


SCENES = (
    ('走步', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
    ('小步跑', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
    ('交叉步', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
    ('垫步', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
    ('双脚跳', (0.2, 1.0, 0.45, 0.40, 0.30, 3.05, 9.0)),
)


def evaluate(cfg, trials=12):
    tp = fp = fn = 0
    err = {s[0]: [] for s in SCENES}
    bias = {s[0]: [] for s in SCENES}
    for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in SCENES:
        for _ in range(trials):
            truth, feet, stc, tr, hip = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw,
                                                 X0, Y0, ZA, 2.5)
            det = viterbi_stance(tr['L'], tr['R'], cfg, hip)
            if det is None:
                continue
            for f in ('L', 'R'):
                for i in det[f]:
                    if i < 10 or i > 80:
                        continue
                    gt = bool(stc[f][i]); pr = det[f][i]
                    tp += int(gt and pr); fp += int((not gt) and pr); fn += int(gt and not pr)
            mid, anc = solve(tr['L'], tr['R'], det, cfg)
            for i in range(10, 80):
                if i in mid:
                    err[label].append(abs(mid[i][1] - truth[i][1]))
                    bias[label].append(mid[i][1] - truth[i][1])
    med = {s[0]: q(err[s[0]], .5) for s in SCENES}
    return dict(rec=pct(tp, tp + fn), prec=pct(tp, tp + fp), err=err, bias=bias,
                med=med, score=float(np.mean([v for v in med.values() if math.isfinite(v)])))


def row(name, r):
    print('%-32s %6.1f%% %6.1f%% ' % (name, r['rec'], r['prec'])
          + ' '.join('%7.3f' % r['med'][s[0]] for s in SCENES)
          + '   均值 %.3f' % r['score'])


print('=== §1 修兜底：速度外推 vs 保持 ===')
print('%-32s %7s %7s %8s %8s %8s %8s %8s' % ('配置', '召回', '精确', '走步', '小步跑', '交叉步', '垫步', '双脚跳'))
base = dict(CFG)
r_hold = evaluate(dict(base, EXTRAP='hold'))
row('兜底=保持锚点（上一轮）', r_hold)
r_vel = evaluate(dict(base, EXTRAP='vel'))
row('兜底=速度外推', r_vel)

print('\n=== §2 髋邻近度线索（λ 扫描，兜底=速度外推）===')
best = (r_vel['score'], '速度外推', dict(base, EXTRAP='vel'), r_vel)
for lam in (0.5, 1.0, 2.0, 4.0):
    for sc in (0.5,):
        c = dict(base, EXTRAP='vel', HIP_LAMBDA=lam, HIP_SCALE=sc)
        rr = evaluate(c)
        row('λ=%.1f HIP_SCALE=%.1f' % (lam, sc), rr)
        if rr['score'] < best[0]:
            best = (rr['score'], 'λ=%.1f' % lam, c, rr)

print('\n=== §3 AIR_COST 扫描（分支 B：允许「两脚都在空中」）===')
for air in (0.5, 1.0, 2.0, 4.0):
    c = dict(best[2]); c['AIR_COST'] = air
    rr = evaluate(c)
    row('AIR_COST=%.1f' % air, rr)
    if rr['score'] < best[0]:
        best = (rr['score'], best[1] + ' AIR=%.1f' % air, c, rr)

print('\n=== §4 MINRUN 扫描 ===')
for mr in (4, 5):
    c = dict(best[2]); c['MINRUN'] = mr
    rr = evaluate(c)
    row('MINRUN=%d' % mr, rr)
    if rr['score'] < best[0]:
        best = (rr['score'], best[1] + ' MINRUN=%d' % mr, c, rr)

BEST, RB = best[2], best[3]
print('\n★ 选定：%s（五场景中位误差均值 %.3f m；基线 %.3f m）'
      % (best[1], best[0], r_hold['score']))
print('   召回 %.1f%%，精确 %.1f%%（基线 %.1f%% / %.1f%%）'
      % (RB['rec'], RB['prec'], r_hold['rec'], r_hold['prec']))
print('   有符号偏差：' + '  '.join('%s %+.3f' % (s[0], q(RB['bias'][s[0]], .5)) for s in SCENES))
print('   基线有符号：' + '  '.join('%s %+.3f' % (s[0], q(r_hold['bias'][s[0]], .5)) for s in SCENES))

print('\n=== §5 分支 B 验证：真弹道跳跃的 g_eff（应为 9.81）===')
print('%-28s %8s %10s %12s %10s %10s'
      % ('腾空 T', '腾空段', 'g_eff中位', 'p10~p90', 'B̂ ΔY', 'naive ΔY'))
for T, X0, Y0, lab in ((0.20, 3.05, 9.0, '0.20 s'), (0.27, 3.05, 9.0, '0.27 s'),
                       (0.33, 3.05, 12.6, '0.33 s 远端')):
    for sig in (1.0, 2.5):
        gs, eb, en = [], [], []
        for _ in range(20):
            truth, feet, stc, tr, hip = sim_jump(90, 30.0, X0, Y0, 0.4, 1.2, 1.5, T, ZA, sig)
            det = viterbi_stance(tr['L'], tr['R'], BEST, hip)
            if det is None:
                continue
            mid, anc = solve(tr['L'], tr['R'], det, BEST)
            for i in range(10, 80):
                if i in mid:
                    eb.append(abs(mid[i][1] - truth[i][1]))
                gl, sl = ray_params(tr['L'][i][0] / VID_W, tr['L'][i][1] / VID_H)
                gr, sr = ray_params(tr['R'][i][0] / VID_W, tr['R'][i][1] / VID_H)
                en.append(abs(((gl[1] + ZA * sl[1]) + (gr[1] + ZA * sr[1])) / 2 - truth[i][1]))
            for (i0, i1) in air_segments(det):
                Ta = (i1 - i0) / 30.0
                if Ta < 0.15:
                    continue
                for f, trf in (('L', tr['L']), ('R', tr['R'])):
                    pv = [a for a in anc[f] if a[1] < i0]; nx = [a for a in anc[f] if a[0] > i1]
                    if not (pv and nx):
                        continue
                    a, b = pv[-1], nx[0]
                    hs = []
                    for i in range(i0, i1 + 1):
                        tau = (i - i0) / 30.0
                        if tau <= 0 or tau >= Ta or i not in trf:
                            continue
                        g0_, s_ = ray_params(trf[i][0] / VID_W, trf[i][1] / VID_H)
                        w = (i - a[1]) / float(b[0] - a[1])
                        Yi = a[3] + w * (b[3] - a[3])
                        h = (Yi - g0_[1]) / s_[1] - ZA
                        hs.append(h / (0.5 * tau * (Ta - tau)))
                    if len(hs) >= 3:
                        gs.append(float(np.median(hs)))
        print('%-28s %8d %10.2f %12s %10.3f %10.3f'
              % ('%s σ=%.1f' % (lab, sig), len(gs), q(gs, .5),
                 '%.1f~%.1f' % (q(gs, .1), q(gs, .9)), q(eb, .5), q(en, .5)))
print('→ g_eff≈9.81 说明「无支撑段」确实是腾空；水平用线性插值即弹道模型。')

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
                         fu=fx, fv=fy, gf=gf, hip=(hx, hy),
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
print('\nfps %.1f，串链 %d 条' % (FPS, len(chains)))

print('\n=== §6 真实数据：基线 vs 选定配置 ===')
REAL = {}
for name, cfg in (('基线（保持兜底）', dict(base, EXTRAP='hold')), ('选定配置', BEST)):
    n1 = n2 = n0 = tot = 0
    seglen = []
    res_all = []
    for ch in chains:
        trL = {o['i']: o['L'] for o in ch['seq']}
        trR = {o['i']: o['R'] for o in ch['seq']}
        hip = {o['i']: o['hip'] for o in ch['seq']}
        det = viterbi_stance(trL, trR, cfg, hip)
        if det is None:
            continue
        mid, anc = solve(trL, trR, det, cfg)
        for f in ('L', 'R'):
            for (i0, i1, X, Y) in anc[f]:
                seglen.append(i1 - i0 + 1)
        for i in set(det['L']) & set(det['R']):
            tot += 1
            k = int(det['L'][i]) + int(det['R'][i])
            if k == 2:
                n2 += 1
            elif k == 1:
                n1 += 1
            else:
                n0 += 1
        res_all.append((ch, det, mid, anc, {o['i']: o['gf'] for o in ch['seq']}))
    print('\n【%s】' % name)
    print('  ≥1脚支撑 %.2f%%，双脚 %.2f%%，无支撑 %.2f%%（%d 帧次）'
          % (pct(n1 + n2, tot), pct(n2, tot), pct(n0, tot), tot))
    print('  锚点段 %d 个，段长中位 %d 帧（%.0f ms），p25 %d，p75 %d'
          % (len(seglen), q(seglen, .5), q(seglen, .5) * 1000.0 / FPS, q(seglen, .25), q(seglen, .75)))
    dY, dX, dd = [], [], []
    for ch, det, mid, anc, v3 in res_all:
        seq = [(i, mid[i]) for i in sorted(mid)]
        for (a, pa), (b, pb) in zip(seq, seq[1:]):
            if b - a != 1:
                continue
            dX.append(abs(pb[0] - pa[0])); dY.append(abs(pb[1] - pa[1]))
        for i in sorted(mid):
            if i in v3:
                dd.append(mid[i][1] - v3[i][1])
    print('  B̂ 每帧位移：ΔY>0.40 %.3f%%，ΔY>0.60 %.3f%%，ΔX>0.40 %.3f%%（%d）'
          % (pct(sum(1 for x in dY if x > .40), len(dY)),
             pct(sum(1 for x in dY if x > .60), len(dY)),
             pct(sum(1 for x in dX if x > .40), len(dX)), len(dY)))
    print('  B̂_Y − v3_Y：中位 %+.3f m，|差| 中位 %.3f m，p90 %.3f m'
          % (q(dd, .5), q([abs(x) for x in dd], .5), q([abs(x) for x in dd], .90)))
    segs = []
    for ch, det, mid, anc, v3 in res_all:
        segs += air_segments(det)
    L = [b - a + 1 for a, b in segs]
    print('  无支撑段 %d 个；≥6 帧的 %d 个，最长 %d 帧' % (len(segs), sum(1 for x in L if x >= 6), max(L) if L else 0))
    REAL[name] = res_all

print('\n=== §7 真实数据无支撑段的 g_eff（选定配置）===')
gs, seginfo = [], []
for ch, det, mid, anc, v3 in REAL['选定配置']:
    for (i0, i1) in air_segments(det):
        Ta = (i1 - i0) / 30.0
        if Ta < 0.15:
            continue
        trL = {o['i']: o['L'] for o in ch['seq']}
        trR = {o['i']: o['R'] for o in ch['seq']}
        for f, trf in (('L', trL), ('R', trR)):
            pv = [a for a in anc[f] if a[1] < i0]; nx = [a for a in anc[f] if a[0] > i1]
            if not (pv and nx):
                continue
            a, b = pv[-1], nx[0]
            hs = []
            for i in range(i0, i1 + 1):
                tau = (i - i0) / 30.0
                if tau <= 0 or tau >= Ta or i not in trf:
                    continue
                g0_, s_ = ray_params(trf[i][0] / VID_W, trf[i][1] / VID_H)
                w = (i - a[1]) / float(b[0] - a[1])
                Yi = a[3] + w * (b[3] - a[3])
                h = (Yi - g0_[1]) / s_[1] - ZA
                hs.append(h / (0.5 * tau * (Ta - tau)))
            if len(hs) >= 3:
                gs.append(float(np.median(hs)))
                seginfo.append((ch['seq'][0]['t'], i0, i1, Ta, float(np.median(hs))))
print('可算 g_eff 的无支撑段 %d 个；g_eff 中位 %.2f，p10 %.2f，p90 %.2f'
      % (len(gs), q(gs, .5), q(gs, .1), q(gs, .9)))
print('g_eff∈[6,14] 的 %d 个（%.1f%%）→ 真腾空候选'
      % (sum(1 for g in gs if 6 <= g <= 14), pct(sum(1 for g in gs if 6 <= g <= 14), len(gs))))
for t0, i0, i1, Ta, g in sorted(seginfo, key=lambda x: -x[4])[:8]:
    print('   链首帧 t=%.2f  帧 %d~%d  T=%.3f s  g_eff=%.2f' % (t0, i0, i1, Ta, g))

print('\n=== §8 353→354 那例（选定配置）===')
for ch, det, mid, anc, v3 in REAL['选定配置']:
    hit = [o['i'] for o in ch['seq']
           if abs(o['t'] - 11.767) < 1e-6 or abs(o['t'] - 11.800) < 1e-6]
    if len(hit) < 2:
        continue
    print('链（首帧 t=%.2f）' % ch['seq'][0]['t'])
    for i in sorted(hit):
        o = [x for x in ch['seq'] if x['i'] == i][0]
        print('  帧 %d t=%.3f  v3Y=%.3f  支撑 L=%s R=%s  B̂Y=%s'
              % (i, o['t'], o['gf'][1], det['L'].get(i), det['R'].get(i),
                 ('%.3f' % mid[i][1]) if i in mid else 'n/a'))
