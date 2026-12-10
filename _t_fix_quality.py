# -*- coding: utf-8 -*-
"""脚点修正算法对比：无修正 / 时域平滑(tri) / 卡尔曼(kf) / 分支A(brA)。

问句：一个人真正站着不动的时候，哪种算法给出的脚点最稳？
数据：sig/pose_tracks_ylp640_256.json 里每个检测的脚点 `ix/iy`，
      按 _t_gt.json 的「这一帧这个框是谁」分成一条条人的轨迹。
      不碰追踪结果，只比「同一个人的同一批脚点，四种修正各算一遍」。
判据：静止帧上，修正值与「长窗中位」的偏差（越小越稳），
      以及静止帧上仍然出现的大跳（相邻帧位移 > 0.10 米）占比。
"""
import json
import math
import statistics as st

FPS = 30
TRK = 'sig/pose_tracks_ylp640_256.json'
GTL = '_t_gt.json'
HIL = '_t_hi.json'

# ---------- 与页面同一套常量 ----------
FIX_ZA = 0.08
FIX_SIG_KP = 2.5
FIX_SIG_STILL = FIX_SIG_KP * math.sqrt(2)
FIX_SIG_SWING = 18.0
FIX_SWITCH = 2.2
FIX_AIR = 0.5
FIX_MINRUN = 5
FIX_TRI_K = 3
KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]]
KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]]
_q = 1e-7
KF_Q = [[_q / 20, _q / 8, _q / 6], [_q / 8, _q / 3, _q / 2], [_q / 6, _q / 2, _q]]
KF_R = 0.12 * 0.12
KF_VMAX = 12 / 30
KF_AMAX = 5.5 / (30 * 30)

HI = json.load(open(HIL, encoding='utf-8'))
GT = json.load(open(GTL, encoding='utf-8'))
TR = json.load(open(TRK, encoding='utf-8'))


def applyH(H, x, y):
    d = H[2][0] * x + H[2][1] * y + H[2][2]
    if not d:
        return None
    return [(H[0][0] * x + H[0][1] * y + H[0][2]) / d,
            (H[1][0] * x + H[1][1] * y + H[1][2]) / d]


def toCourt(ix, iy):
    q0 = applyH(HI['Hg'], ix * 640, iy * 360)
    if not q0:
        return None
    return [q0[0] * HI['SC'][0], q0[1] * HI['SC'][1]]


key = lambda b: ','.join('%.6f' % x for x in b)

# ---------- 按人收集脚点 ----------
gt = {}
for f, L in enumerate(GT['frames']):
    m = {}
    for d in L:
        if d.get('who') is not None and d['who'] >= 0:
            m[key(d['bbox'])] = d['who']
    gt[f] = m

series = {}
for row in TR['rows']:
    f = int(round(row['t'] * FPS))
    for d in row['dets']:
        w = gt.get(f, {}).get(key(d['bbox']))
        if w is None:
            continue
        g = toCourt(d['ix'], d['iy'])
        if not g:
            continue
        kp = d.get('kpts') or []
        ok = lambda j: kp[j] and kp[j][2] >= 0.2
        series.setdefault(w, []).append({
            'f': f, 'g': g, 'ft': [d['ix'], d['iy']],
            'aL': [kp[15][0], kp[15][1]] if ok(15) else None,
            'aR': [kp[16][0], kp[16][1]] if ok(16) else None,
        })

# ---------- 四种修正 ----------
def smooth_tri(s):
    out = []
    for k, q in enumerate(s):
        sw = sx = sy = 0.0
        for j in range(-FIX_TRI_K, FIX_TRI_K + 1):
            m = k + j
            if m < 0 or m >= len(s):
                continue
            if abs(s[m]['f'] - q['f']) > FIX_TRI_K + 1:
                continue
            w = FIX_TRI_K + 1 - abs(j)
            sw += w
            sx += w * s[m]['g'][0]
            sy += w * s[m]['g'][1]
        out.append([sx / sw, sy / sw])
    return out


def mat3mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def kf_run(s):
    P = [[[0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.0001]],
         [[0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.0001]]]
    p = list(s[0]['g'])
    v = [0.0, 0.0]
    a = [0.0, 0.0]
    out = []

    def clamp(ax):
        v[ax] = max(-KF_VMAX, min(KF_VMAX, v[ax]))
        a[ax] = max(-KF_AMAX, min(KF_AMAX, a[ax]))

    def predict():
        nonlocal P
        for ax in range(2):
            p[ax] += v[ax] + 0.5 * a[ax]
            v[ax] += a[ax]
            Pm = mat3mul(mat3mul(KF_F, P[ax]), KF_FT)
            for i in range(3):
                for j in range(3):
                    Pm[i][j] += KF_Q[i][j]
            P[ax] = Pm
            clamp(ax)

    for k, q in enumerate(s):
        if k > 0:
            steps = max(1, q['f'] - s[k - 1]['f'])
            for _ in range(steps):
                predict()
        y = [q['g'][0] - p[0], q['g'][1] - p[1]]
        S = [P[0][0][0] + KF_R, P[1][0][0] + KF_R]
        for ax in range(2):
            Pm = P[ax]
            K = [Pm[0][0] / S[ax], Pm[1][0] / S[ax], Pm[2][0] / S[ax]]
            p[ax] += K[0] * y[ax]
            v[ax] += K[1] * y[ax]
            a[ax] += K[2] * y[ax]
            row0 = list(Pm[0])
            for i in range(3):
                for j in range(3):
                    Pm[i][j] -= K[i] * row0[j]
            clamp(ax)
        out.append([p[0], p[1]])
    return out


STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]


def emit(d, swing):
    s = FIX_SIG_SWING if swing else FIX_SIG_STILL
    return -0.5 * (d / s) ** 2 - math.log(s)


def trans(a, b):
    c = 0.0
    if a != b:
        c += FIX_SWITCH
    if a[0] + a[1] == 2:
        c += FIX_AIR
    if b[0] + b[1] == 2:
        c += FIX_AIR
    return c


def viterbi(trL, trR):
    idx = sorted(i for i in trL if i in trR)
    if len(idx) < 4:
        return None
    dL, dR = {}, {}
    for k in range(1, len(idx)):
        a, b = idx[k - 1], idx[k]
        if b - a != 1:
            continue
        dL[b] = math.hypot(trL[b][0] - trL[a][0], trL[b][1] - trL[a][1])
        dR[b] = math.hypot(trR[b][0] - trR[a][0], trR[b][1] - trR[a][1])
    seq = [i for i in idx if i in dL]
    if len(seq) < 4:
        return None
    n, S = len(seq), 4
    cost, back = [], []
    for k, i in enumerate(seq):
        e = [emit(dL[i], s[0]) + emit(dR[i], s[1]) for s in STATES]
        c = [0.0] * S
        bk = [0] * S
        if k == 0:
            c = list(e)
        else:
            for j in range(S):
                best, bm = -1e18, 0
                for m in range(S):
                    v = cost[k - 1][m] - trans(STATES[m], STATES[j])
                    if v > best:
                        best, bm = v, m
                c[j] = best + e[j]
                bk[j] = bm
        cost.append(c)
        back.append(bk)
    s = max(range(S), key=lambda j: cost[n - 1][j])
    path = [s]
    for k in range(n - 1, 0, -1):
        path.append(back[k][path[-1]])
    path.reverse()
    out = {'L': {}, 'R': {}}
    for k, i in enumerate(seq):
        out['L'][i] = STATES[path[k]][0] == 0
        out['R'][i] = STATES[path[k]][1] == 0
    for f in ('L', 'R'):
        run = []
        for i in seq:
            if out[f][i]:
                run.append(i)
            else:
                if run and len(run) < FIX_MINRUN:
                    for j in run:
                        out[f][j] = False
                run = []
        if run and len(run) < FIX_MINRUN:
            for j in run:
                out[f][j] = False
    return out


def anchor(tr, flags):
    """支撑段取中位，摆动段线性插值。tr: 帧 → 地面坐标。"""
    keys = sorted(tr)
    runs, cur = [], []
    for i in keys:
        if flags.get(i):
            cur.append(i)
        else:
            if cur:
                runs.append((cur[0], cur[-1]))
                cur = []
    if cur:
        runs.append((cur[0], cur[-1]))
    anc = []
    for i0, i1 in runs:
        pts = [tr[i] for i in range(i0, i1 + 1) if i in tr]
        if not pts:
            continue
        anc.append({'i0': i0, 'i1': i1,
                    'x': st.median(p[0] for p in pts), 'y': st.median(p[1] for p in pts)})
    if not anc:
        return None
    pf = {}
    for i in keys:
        hit = next((a for a in anc if a['i0'] <= i <= a['i1']), None)
        if hit:
            pf[i] = [hit['x'], hit['y']]
            continue
        pv = [a for a in anc if a['i1'] < i]
        nx = [a for a in anc if a['i0'] > i]
        if pv and nx:
            a, b = pv[-1], nx[0]
            w = (i - a['i1']) / (b['i0'] - a['i1'])
            pf[i] = [a['x'] + w * (b['x'] - a['x']), a['y'] + w * (b['y'] - a['y'])]
        elif pv:
            pf[i] = [pv[-1]['x'], pv[-1]['y']]
        else:
            pf[i] = [nx[0]['x'], nx[0]['y']]
    return pf


def bra_run(s):
    pxL = {q['f']: [q['aL'][0] * 1920, q['aL'][1] * 1080] for q in s if q['aL']}
    pxR = {q['f']: [q['aR'][0] * 1920, q['aR'][1] * 1080] for q in s if q['aR']}
    stc = viterbi(pxL, pxR)
    if not stc:
        return None
    gL = {q['f']: toCourt(q['aL'][0], q['aL'][1]) for q in s if q['aL']}
    gR = {q['f']: toCourt(q['aR'][0], q['aR'][1]) for q in s if q['aR']}
    pL = anchor({k: v for k, v in gL.items() if v}, stc['L'])
    pR = anchor({k: v for k, v in gR.items() if v}, stc['R'])
    if not pL or not pR:
        return None
    return [([(pL[q['f']][0] + pR[q['f']][0]) / 2,
              (pL[q['f']][1] + pR[q['f']][1]) / 2]
             if q['f'] in pL and q['f'] in pR else None) for q in s]


# ---------- 静止帧判定：长窗中位几乎不动 ----------
def local_med(points, frames, half=15):
    """每个点取前后各 half 帧的中位（只算真实存在的帧）。"""
    n = len(points)
    med = []
    for k in range(n):
        lo = k
        while lo > 0 and frames[k] - frames[lo - 1] <= half:
            lo -= 1
        hi = k
        while hi < n - 1 and frames[hi + 1] - frames[k] <= half:
            hi += 1
        xs = [points[m][0] for m in range(lo, hi + 1) if points[m] is not None]
        ys = [points[m][1] for m in range(lo, hi + 1) if points[m] is not None]
        med.append([st.median(xs), st.median(ys)] if xs else None)
    return med


def stationary_mask(med, frames, rap=0.05):
    mask = []
    for k in range(len(med)):
        a = max(0, k - 5)
        b = min(len(med) - 1, k + 5)
        if med[a] is None or med[b] is None:
            mask.append(False)
            continue
        mask.append(math.hypot(med[b][0] - med[a][0], med[b][1] - med[a][1]) <= rap)
    return mask


def stats(vals):
    if not vals:
        return None
    vals = sorted(vals)
    n = len(vals)
    return {'n': n, 'med': vals[n // 2], 'p90': vals[min(n - 1, int(n * 0.9))]}


ALL = {}
cov = {}
BIAS = {}
for w, s in sorted(series.items()):
    if len(s) < 60:
        continue
    s.sort(key=lambda q: q['f'])
    frames = [q['f'] for q in s]
    raw = [q['g'] for q in s]
    tri = smooth_tri(s)
    kf = kf_run(s)
    bra = bra_run(s)
    cov[w] = (sum(1 for v in bra if v), len(s)) if bra else (0, len(s))
    base = local_med(raw, frames)
    mask = stationary_mask(base, frames)
    for name, out in (('raw', raw), ('tri', tri), ('kf', kf), ('brA', bra)):
        if out is None:
            continue
        jump, n, step, mstep = 0, 0, [], []
        prev = None
        for k, q in enumerate(s):
            if out[k] is None:
                prev = None
                continue
            if prev is not None and q['f'] - prev[0] == 1:
                d = math.hypot(out[k][0] - prev[1][0], out[k][1] - prev[1][1])
                if mask[k]:
                    step.append(d)
                    if d > 0.10:
                        jump += 1
                else:
                    mstep.append(d)
            if mask[k]:
                n += 1
            prev = (q['f'], out[k])
        ALL.setdefault(name, []).append({'who': w, 'n': n,
                                         'step': stats(step), 'mstep': stats(mstep),
                                         'jump': jump, 'rate': (jump / max(1, len(step)))})
    if bra:
        dd = [math.hypot(bra[k][0] - raw[k][0], bra[k][1] - raw[k][1])
              for k in range(len(s)) if bra[k] is not None]
        BIAS[w] = st.median(dd) if dd else None


print('脚点帧间位移（与绝对位置无关；单位：米）')
print('%-5s %8s %11s %10s %11s' % ('算法', '静止帧', '静止位移中位', '大跳占比', '移动位移中位'))
for name in ('raw', 'tri', 'kf', 'brA'):
    rows = ALL.get(name) or []
    tot = sum(r['n'] for r in rows)
    sm = st.median([r['step']['med'] for r in rows if r['step']]) if rows else 0
    pp = st.median([r['step']['p90'] for r in rows if r['step']]) if rows else 0
    mm = st.median([r['mstep']['med'] for r in rows if r['mstep']]) if rows else 0
    jr = sum(r['jump'] for r in rows) / max(1, sum(len([1]) * r['step']['n'] for r in rows if r['step']))
    print('%-5s %8d %11.3f %9.1f%% %11.3f' % (name, tot, sm, jr * 100, mm))
print('（静止位移 90 分位：raw %.3f / tri %.3f / kf %.3f / brA %.3f）'
      % tuple(st.median([r['step']['p90'] for r in ALL[n] if r['step']]) for n in ('raw','tri','kf','brA')))
print('（移动位移 90 分位：raw %.3f / tri %.3f / kf %.3f / brA %.3f）'
      % tuple(st.median([r['mstep']['p90'] for r in ALL[n] if r['mstep']]) for n in ('raw','tri','kf','brA')))
print()
print('brA 与 raw 的固定偏移（米；brA 投影在踝高 8 cm 的平面，raw 投影在地面）')
print('  ' + '  '.join('%s %.2f' % (GT['names'][w], BIAS[w]) for w in sorted(BIAS) if BIAS[w]))
print()
who = GT['names']
print('逐人明细（静止帧位移中位 / 大跳占比）')
for i in range(len(ALL['raw'])):
    line = '%-6s' % who[ALL['raw'][i]['who']]
    for name in ('raw', 'tri', 'kf', 'brA'):
        r = ALL[name][i]
        line += '  %s %.3f/%.1f%%' % (name, r['step']['med'] if r['step'] else -1,
                                      r['rate'] * 100)
    print(line)
print()
print('brA 有脚的帧覆盖：', {who[w]: '%d/%d' % c for w, c in cov.items()})
