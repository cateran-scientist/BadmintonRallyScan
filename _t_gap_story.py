"""临时分析（只读 pose_exp_results.json，不改生产代码）：
把 index.html 的 trackRows() 逐行移植到 Python，输出 1.3~2.5 s 每一帧的完整决策日志。

为什么要移植：前端用的是「匈牙利 + 常加速度卡尔曼」，_t_pose_gapstats.py 用的是贪心、
没有卡尔曼，只能看相对多少。要讲清楚「断轨是怎么被决定的」，必须用同一套判据。
移植对照：index.html 第 1820-2044 行（footXOf / KF_* / hungarian / trackRows / measure）。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402

W, H = 640, 360
SC = (rs.COURT_W_M / rs.GR_W, rs.COURT_L_M / rs.GR_H)

MAX_STEP, MAX_GAP, MAX_GAP_OCC = 0.40, 8, 30
KF_F = [[1, 1, 0.5], [0, 1, 1], [0, 0, 1]]
KF_FT = [[1, 0, 0], [1, 1, 0], [0.5, 1, 1]]
_q = 1e-7
KF_Q = [[_q / 20, _q / 8, _q / 6], [_q / 8, _q / 3, _q / 2], [_q / 6, _q / 2, _q]]
KF_R = 0.12 * 0.12
KF_VMAX, KF_AMAX = 12 / 30, 5.5 / (30 * 30)


# ---------- 卡尔曼（逐行对照 index.html） ----------
def mat3mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def kf_clamp(kf, ax):
    kf['v'][ax] = max(-KF_VMAX, min(KF_VMAX, kf['v'][ax]))
    kf['a'][ax] = max(-KF_AMAX, min(KF_AMAX, kf['a'][ax]))


def kf_new(x, y):
    P = lambda: [[0.01, 0, 0], [0, 0.04, 0], [0, 0, 0.0001]]
    return {'p': [x, y], 'v': [0.0, 0.0], 'a': [0.0, 0.0], 'P': [P(), P()]}


def kf_predict(kf):
    for ax in (0, 1):
        kf['p'][ax] += kf['v'][ax] + 0.5 * kf['a'][ax]
        kf['v'][ax] += kf['a'][ax]
        P = mat3mul(mat3mul(KF_F, kf['P'][ax]), KF_FT)
        for i in range(3):
            for j in range(3):
                P[i][j] += KF_Q[i][j]
        kf['P'][ax] = P
        kf_clamp(kf, ax)


def kf_innovate(kf, z):
    y = [z[0] - kf['p'][0], z[1] - kf['p'][1]]
    S = [kf['P'][0][0][0] + KF_R, kf['P'][1][0][0] + KF_R]
    d2 = y[0] ** 2 / max(1e-9, S[0]) + y[1] ** 2 / max(1e-9, S[1])
    return y, S, d2


def kf_update(kf, y, S):
    for ax in (0, 1):
        P = kf['P'][ax]
        K = [P[0][0] / S[ax], P[1][0] / S[ax], P[2][0] / S[ax]]
        kf['p'][ax] += K[0] * y[ax]
        kf['v'][ax] += K[1] * y[ax]
        kf['a'][ax] += K[2] * y[ax]
        row0 = list(P[0])
        for i in range(3):
            for j in range(3):
                P[i][j] -= K[i] * row0[j]
        kf_clamp(kf, ax)


def hungarian(cost):
    n = len(cost)
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float('inf')] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta, j1 = float('inf'), 0
            for j in range(1, n + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = [-1] * n
    for j in range(1, n + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    return ans


# ---------- 数据 ----------
def load_court():
    with open(ROOT / 'app_state.json', encoding='utf-8') as f:
        st = json.load(f)
    for k, v in st.items():
        if isinstance(v, dict) and 'annot.mp4' in str(k):
            return v.get('court')
    return None


def proj(Hg, x, y):
    v = Hg @ np.array([x, y, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (v[0] / v[2] * SC[0], v[1] / v[2] * SC[1])


def measure(p, Hg):
    b, kp = p['bbox'], p['kpts']
    xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
    fx = (sum(xs) / len(xs)) if len(xs) >= 2 else (b[0] + b[2]) / 2.0
    q = proj(Hg, fx * W, b[3] * H)
    if q is None or not all(map(math.isfinite, q)):
        return None
    if q[0] < -12 or q[0] > 18 or q[1] < -12 or q[1] > 26:
        return None
    return dict(f=q, w=(b[2] - b[0]) * W, h=(b[3] - b[1]) * H,
                ix=fx, iy=b[3], score=p.get('score', float('nan')), p=p)


def track_rows(rows, Hg, t0, t1, verbose=True, gap_plain=None, stat=None, snap=None):
    """snap: 传一个 dict 进来，会在每次更新后记录 (t, id) 的卡尔曼状态与观测，
    用来做「墓碑里该留什么」的预测误差实验。"""
    if gap_plain is not None:
        globals()['_GAP_PLAIN_OVERRIDE'] = gap_plain
    active = []
    next_id = 1
    out = []
    for i, row in enumerate(rows):
        t, boxes = row[0], (row[1] or [])
        infos = [m for m in (measure(p, Hg) for p in boxes) if m]
        for tr in active:
            kf_predict(tr['kf'])

        def gap_limit(tr):
            for o in active:
                if o is tr:
                    continue
                if math.hypot(tr['kf']['p'][0] - o['kf']['p'][0],
                              tr['kf']['p'][1] - o['kf']['p'][1]) < 1.0:
                    if stat is not None:
                        stat['n_occ_tr_frame'] = stat.get('n_occ_tr_frame', 0) + 1
                        k = (tr['id'], o['id'])
                        stat.setdefault('pairs', {}).setdefault(k, 0)
                        stat['pairs'][k] += 1
                        # 双方都已经断了 >=2 帧 → 两条「死轨迹」互相触发（僵尸互保）
                        if i - tr['last'] >= 2 and i - o['last'] >= 2:
                            stat['n_zombie'] = stat.get('n_zombie', 0) + 1
                        if i - tr['last'] >= 2 and i - o['last'] < 2:
                            stat['n_real_occ'] = stat.get('n_real_occ', 0) + 1
                    return MAX_GAP_OCC
            return globals().get('_GAP_PLAIN_OVERRIDE', MAX_GAP)

        if t0 <= t <= t1 and verbose:
            print('\n--- 帧 %d  t=%.3f ---' % (i, t))
            print('  active: ' + ', '.join(
                '#%d(last=%d, 预测(%.2f,%.2f), 上限=%d)'
                % (tr['id'], tr['last'], tr['kf']['p'][0], tr['kf']['p'][1], gap_limit(tr))
                for tr in active) if active else '  active: (空)')
            print('  检测: ' + ', '.join(
                'd%d(%.2f,%.2f, 分数%.2f, %.0fx%.0f)'
                % (j, m['f'][0], m['f'][1], m['score'], m['w'], m['h'])
                for j, m in enumerate(infos)))

        active_now = [tr for tr in active if i - tr['last'] <= gap_limit(tr)]
        if t0 <= t <= t1 and verbose:
            drop = [tr['id'] for tr in active if tr not in active_now]
            if drop:
                print('  → 参与匹配前先踢掉（超过自身断轨上限）：' +
                      ', '.join('#%d' % d for d in drop))

        used = [False] * len(infos)
        cur = []
        if active_now and infos:
            nT, nD = len(active_now), len(infos)
            N = max(nT, nD)
            BIG, UNMATCH = 1e6, 1e5
            C = [[0.0] * N for _ in range(N)]
            pinfo = [[None] * N for _ in range(N)]
            for r in range(N):
                for c in range(N):
                    if r < nT and c < nD:
                        tr, it = active_now[r], infos[c]
                        gap = i - tr['last']
                        gl = min(gap, MAX_GAP)
                        step = math.hypot(it['f'][0] - tr['z'][0],
                                          it['f'][1] - tr['z'][1])
                        size_ok = (0.5 <= (it['w'] + 1) / (tr['w'] + 1) <= 2.0 and
                                   0.5 <= (it['h'] + 1) / (tr['h'] + 1) <= 2.0)
                        if step > MAX_STEP * gl + 0.05 or not size_ok:
                            C[r][c] = BIG
                        else:
                            y, S, d2 = kf_innovate(tr['kf'], it['f'])
                            C[r][c] = math.sqrt(d2) + 0.2 * step
                            pinfo[r][c] = dict(step=step, gap=gap, y=y, S=S, size_ok=size_ok)
                    else:
                        C[r][c] = UNMATCH if (r < nT or c < nD) else 0.0
            asg = hungarian(C)
            if t0 <= t <= t1 and verbose:
                print('  匈牙利结果：')
            for r in range(nT):
                c = asg[r]
                pc = pinfo[r][c] if 0 <= c < nD else None
                tr = active_now[r]
                if not pc:
                    if t0 <= t <= t1 and verbose:
                        print('    #%d 没配上' % tr['id'])
                    continue
                it = infos[c]
                used[c] = True
                step, gap = pc['step'], pc['gap']
                if t0 <= t <= t1 and verbose:
                    hard = (step > MAX_STEP * gap + 1e-9)
                    print('    #%d ← d%d   step=%.2f m / gap=%d 帧'
                          ' (硬门 %.2f m)%s  代价 %.2f'
                          % (tr['id'], c, step, gap, MAX_STEP * gap,
                             '  ★超物理门' if hard else '', C[r][c]))
                kf_update(tr['kf'], pc['y'], pc['S'])
                tr['z'] = it['f']
                tr['w'], tr['h'], tr['last'] = it['w'], it['h'], i
                if snap is not None:
                    import copy as _copy
                    snap[(round(t, 3), tr['id'])] = dict(
                        kf=_copy.deepcopy(tr['kf']), f=tuple(it['f']),
                        w=it['w'], h=it['h'])
                cur.append((tr['id'], it))
        for j, it in enumerate(infos):
            if used[j]:
                continue
            tr = {'id': next_id, 'kf': kf_new(it['f'][0], it['f'][1]), 'z': it['f'],
                  'w': it['w'], 'h': it['h'], 'last': i}
            next_id += 1
            active.append(tr)
            cur.append((tr['id'], it))
            if t0 <= t <= t1 and verbose:
                print('    ★ 新建 #%d ← d%d (%.2f, %.2f)' % (tr['id'], j, it['f'][0], it['f'][1]))
        for k in range(len(active) - 1, -1, -1):
            if i - active[k]['last'] > gap_limit(active[k]):
                if t0 <= t <= t1 and verbose:
                    print('    ✗ 淘汰 #%d（已断 %d 帧，上限 %d）'
                          % (active[k]['id'], i - active[k]['last'], gap_limit(active[k])))
                active.pop(k)
        out.append((t, cur))
    return out, next_id - 1


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(load_court(), W, H)
    var = sys.argv[1] if len(sys.argv) > 1 else 'ylp640'
    t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.55
    t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 2.45
    gp = int(sys.argv[4]) if len(sys.argv) > 4 else None
    rows = d['people'][var]
    out, nid = track_rows(rows, Hg, t0, t1, gap_plain=gp)
    print('\n===== %s  t=%.2f~%.2f  ID 序列 =====' % (var, t0, t1))
    for t, cur in out:
        if t0 <= t <= t1:
            print('t=%.3f  %s' % (t, ' '.join('#%d' % i for i, _ in cur)))
    print('前 %.1f s 内新建到 #%d' % (t1, nid))


if __name__ == '__main__':
    main()
