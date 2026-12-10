# 只读实验：分支 A 判据提精确率 + 分支 B（腾空）兜底，参数消融。
#
# 上一轮（_t_stance_hmm.py）的结论与遗留问题：
#   · 理想标记下 0.025~0.081 m（方法上限，无偏）；实际 Viterbi 0.120~0.268 m，精确只 22~59%
#   · 垫步 0.543 m / 双脚跳 1.515 m 失效
#   · 关键认识：**水平方向上「腾空段线性插值」本身就是弹道模型**（腾空无水平外力 ⇒ 地面位置对时间严格线性）
#     ⇒ 分支 B 要补的不是插值，而是 ① 让判据敢说「两脚都在空中」（现在 AIR_COST 太高，硬把一只脚标成支撑
#     → 造出错误锚点）；② 用竖直通道的 g_eff 检验无支撑段是不是真腾空。
#
# 本脚本做三件事：
#   §1 参数消融（AIR_COST / SIG_SWING / MINRUN / 锚点验证）
#   §2 锚点验证两条（段内离散度、髋一致性）各自的贡献
#   §3 分支 B：无支撑段的 g_eff 检验
#   §4 真实数据
#
# 不改 index.html / app_server.py，不碰 8766。数据只用第二步 ylp640_320。
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_320'
ZA = 0.08            # 踝高
ZC = 0.80            # 髋高（_t_ballistic 自标定）
SIG_KP = 2.5
SIG_STILL = SIG_KP * math.sqrt(2)
G0 = 9.81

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


# ---------------- 可调参数 ----------------
CFG = dict(SIG_SWING=18.0, AIR_COST=4.0, SWITCH_COST=2.2, MINRUN=3,
           SPREAD_THR=None, HIP_THR=None)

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


def build_anchors(tr, flags, cfg, hip=None):
    """支撑段 → 锚点。带两条验证：段内离散度、髋一致性。"""
    rr, cur = [], []
    for i in sorted(tr):
        if flags.get(i, False):
            cur.append(i)
        else:
            if cur:
                rr.append((cur[0], cur[-1])); cur = []
    if cur:
        rr.append((cur[0], cur[-1]))
    anc, rej = [], {'spread': 0, 'hip': 0, 'nan': 0}
    for (i0, i1) in rr:
        pts = [reading(tr[i][0], tr[i][1], ZA) for i in range(i0, i1 + 1) if i in tr]
        pts = [p for p in pts if all(map(math.isfinite, p))]
        if not pts:
            rej['nan'] += 1
            continue
        ys = [p[1] for p in pts]
        X, Y = float(np.median([p[0] for p in pts])), float(np.median(ys))
        if cfg['SPREAD_THR'] is not None and len(ys) >= 3:
            if mad_std(ys) > cfg['SPREAD_THR']:
                rej['spread'] += 1
                continue
        if cfg['HIP_THR'] is not None and hip is not None:
            hy = [reading(hip[i][0], hip[i][1], ZC)[1] for i in range(i0, i1 + 1) if i in hip]
            hy = [v for v in hy if math.isfinite(v)]
            if hy and abs(Y - float(np.median(hy))) > cfg['HIP_THR']:
                rej['hip'] += 1
                continue
        anc.append((i0, i1, X, Y))
    return anc, rej


def solve(trL, trR, stc, cfg, hip=None):
    pos, anc_all, rej_all = {}, {}, {}
    for f, tr in (('L', trL), ('R', trR)):
        anc, rej = build_anchors(tr, stc[f], cfg, hip)
        anc_all[f] = anc; rej_all[f] = rej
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
    out = {}
    if 'L' in pos and 'R' in pos:
        for i in set(pos['L']) & set(pos['R']):
            out[i] = ((pos['L'][i][0] + pos['R'][i][0]) / 2, (pos['L'][i][1] + pos['R'][i][1]) / 2)
    return out, anc_all, rej_all


def air_segments(det):
    """两只脚同时判为摆动的连续段 → [(i0, i1)]。"""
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


# ---------------- 合成自检 ----------------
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


SCENES = (
    ('走步 1.5 m/s', (0.4, 1.4, 0.40, 0.60, 0.12, 3.05, 6.0)),
    ('小步跑 3 m/s', (0.8, 2.9, 0.30, 0.55, 0.18, 3.05, 6.0)),
    ('交叉步 3.5 m/s 远端', (1.5, 3.2, 0.28, 0.52, 0.20, 3.05, 10.5)),
    ('垫步 0.06 s 腾空', (0.3, 1.5, 0.22, 0.42, 0.10, 3.05, 9.0)),
    ('双脚跳 0.25 s 腾空', (0.2, 1.0, 0.45, 0.40, 0.30, 3.05, 9.0)),
)


def evaluate(cfg, trials=12, scenes=SCENES, want_detail=False):
    tp = fp = fn = 0
    err = {s[0]: [] for s in scenes}
    bias = {s[0]: [] for s in scenes}
    rej = {'spread': 0, 'hip': 0, 'nan': 0}
    for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in scenes:
        for _ in range(trials):
            truth, feet, stc, tr, hip = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw,
                                                 X0, Y0, ZA, 2.5)
            det = viterbi_stance(tr['L'], tr['R'], cfg)
            if det is None:
                continue
            for f in ('L', 'R'):
                for i in det[f]:
                    if i < 10 or i > 80:
                        continue
                    gt = bool(stc[f][i]); pr = det[f][i]
                    tp += int(gt and pr); fp += int((not gt) and pr); fn += int(gt and not pr)
            mid, anc, rj = solve(tr['L'], tr['R'], det, cfg, hip)
            for k in rej:
                rej[k] += rj['L'][k] + rj['R'][k]
            for i in range(10, 80):
                if i in mid:
                    err[label].append(abs(mid[i][1] - truth[i][1]))
                    bias[label].append(mid[i][1] - truth[i][1])
    return dict(rec=pct(tp, tp + fn), prec=pct(tp, tp + fp), err=err, bias=bias, rej=rej)


def row(name, r):
    e = [q(r['err'][s[0]], .5) for s in SCENES]
    print('%-30s %6.1f%% %6.1f%% ' % (name, r['rec'], r['prec'])
          + ' '.join('%8.3f' % v for v in e))


print('=== §1 参数消融（合成，σ=2.5 px；ΔY 误差中位 m）===')
print('%-30s %7s %7s %8s %8s %8s %8s %8s'
      % ('配置', '召回', '精确', '走步', '小步跑', '交叉步', '垫步', '双脚跳'))
base = dict(CFG)
r = evaluate(base)
row('基线（上一轮）', r)

for air in (1.0, 2.0):
    c = dict(base); c['AIR_COST'] = air
    row('AIR_COST=%.1f' % air, evaluate(c))

for sw in (10.0, 26.0):
    c = dict(base); c['SIG_SWING'] = sw
    row('SIG_SWING=%.0f' % sw, evaluate(c))

for mr in (4, 5):
    c = dict(base); c['MINRUN'] = mr
    row('MINRUN=%d' % mr, evaluate(c))

for sp in (0.10, 0.20):
    c = dict(base); c['SPREAD_THR'] = sp
    row('+段内离散度<%.2f m' % sp, evaluate(c))

for hp in (0.5, 0.8):
    c = dict(base); c['HIP_THR'] = hp
    row('+髋一致性<%.1f m' % hp, evaluate(c))

print('\n=== §2 组合寻优（两两叠加）===')
combos = [
    ('AIR=1.0 + SPREAD<0.15', dict(AIR_COST=1.0, SPREAD_THR=0.15)),
    ('AIR=1.0 + HIP<0.6', dict(AIR_COST=1.0, HIP_THR=0.6)),
    ('AIR=1.0 + SPREAD<0.15 + HIP<0.6', dict(AIR_COST=1.0, SPREAD_THR=0.15, HIP_THR=0.6)),
    ('AIR=1.0 + SPREAD<0.15 + HIP<0.6 + MINRUN=4',
     dict(AIR_COST=1.0, SPREAD_THR=0.15, HIP_THR=0.6, MINRUN=4)),
    ('AIR=2.0 + SPREAD<0.15 + HIP<0.6 + MINRUN=4',
     dict(AIR_COST=2.0, SPREAD_THR=0.15, HIP_THR=0.6, MINRUN=4)),
]
best = None
for name, over in combos:
    c = dict(base); c.update(over)
    rr = evaluate(c)
    row(name, rr)
    score = sum(q(rr['err'][s[0]], .5) for s in SCENES)
    if best is None or score < best[0]:
        best = (score, name, c, rr)
print('\n最优：%s（ΔY 合计 %.3f m）' % (best[1], best[0]))
BEST = best[2]
rb = best[3]
print('有符号偏差：' + '  '.join('%s %+.3f' % (s[0], q(rb['bias'][s[0]], .5)) for s in SCENES))
print('锚点被拒：段内离散度 %d，髋一致性 %d，数值无效 %d'
      % (rb['rej']['spread'], rb['rej']['hip'], rb['rej']['nan']))

print('\n=== §3 分支 B：无支撑段的 g_eff 检验（合成，只看真腾空段）===')
print('水平用线性插值（=弹道水平模型），竖直用 g_eff 检验：')
print('%-24s %8s %10s %10s %10s' % ('场景', '腾空段', 'g_eff中位', 'p10~p90', '判定'))
for label, (vx, vy, step_T, duty, h_sw, X0, Y0) in SCENES:
    gs = []
    for _ in range(12):
        truth, feet, stc, tr, hip = sim_gait(90, 30.0, vx, vy, step_T, duty, h_sw,
                                             X0, Y0, ZA, 2.5)
        det = viterbi_stance(tr['L'], tr['R'], BEST)
        if det is None:
            continue
        mid, anc, rj = solve(tr['L'], tr['R'], det, BEST, hip)
        for (i0, i1) in air_segments(det):
            T = (i1 - i0) / 30.0
            if T < 0.20:
                continue
            for f, trf in (('L', tr['L']), ('R', tr['R'])):
                hs = []
                for i in range(i0, i1 + 1):
                    if i not in trf or i not in mid:
                        continue
                    tau = (i - i0) / 30.0
                    if tau <= 0 or tau >= T:
                        continue
                    g0_, s_ = ray_params(trf[i][0] / VID_W, trf[i][1] / VID_H)
                    pv = [a for a in anc[f] if a[1] < i]; nx = [a for a in anc[f] if a[0] > i]
                    if not (pv and nx):
                        continue
                    a, b = pv[-1], nx[0]
                    w = (i - a[1]) / float(b[0] - a[1])
                    Yi = a[3] + w * (b[3] - a[3])
                    h = (Yi - g0_[1]) / s_[1] - ZA
                    hs.append(h / (0.5 * tau * (T - tau)))
                if len(hs) >= 3:
                    gs.append(float(np.median(hs)))
    if gs:
        med = q(gs, .5)
        verdict = '真腾空' if 6 <= med <= 14 else '非腾空'
        print('%-24s %8d %10.2f %10s %10s'
              % (label, len(gs), med, '%.1f~%.1f' % (q(gs, .1), q(gs, .9)), verdict))
    else:
        print('%-24s %8d %10s %10s %10s' % (label, 0, '-', '-', '无 ≥0.2 s 腾空段'))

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

print('\n=== §4 真实数据：基线 vs 最优配置 ===')
for name, cfg in (('基线（上一轮）', base), ('最优组合', BEST)):
    n1 = n2 = n0 = tot = nseg = 0
    seglen = []
    rej = {'spread': 0, 'hip': 0, 'nan': 0}
    res_all = []
    for ch in chains:
        trL = {o['i']: o['L'] for o in ch['seq']}
        trR = {o['i']: o['R'] for o in ch['seq']}
        hip = {o['i']: o['hip'] for o in ch['seq']}
        det = viterbi_stance(trL, trR, cfg)
        if det is None:
            continue
        mid, anc, rj = solve(trL, trR, det, cfg, hip)
        for k in rej:
            rej[k] += rj['L'][k] + rj['R'][k]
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
    print('  锚点段 %d 个，段长中位 %d 帧（%.0f ms），p25 %d，p75 %d；被拒：离散度 %d / 髋 %d'
          % (len(seglen), q(seglen, .5), q(seglen, .5) * 1000.0 / FPS, q(seglen, .25),
             q(seglen, .75), rej['spread'], rej['hip']))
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
    print('  无支撑段 %d 个；≥0.2 s（6 帧）的 %d 个，最长 %d 帧'
          % (len(segs), sum(1 for x in L if x >= 6), max(L) if L else 0))
    if name.startswith('最优'):
        BEST_RES = res_all

print('\n=== §5 353→354 那例（最优配置）===')
for ch, det, mid, anc, v3 in BEST_RES:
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
