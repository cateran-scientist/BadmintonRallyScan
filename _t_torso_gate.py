# 只读实验：方案三「躯干长度作闸门」可行性与原型。
#
# 数据：pose_exp_results.json 的 people['ylp640_320']（第二步）。不读 ylp640。
# 标定：app_state.json 的 court 线（left/right/near/far/net/net_band/post_l/post_r）。
#
# 思路：
#   竖直位移（起跳/落地）和地面纵深位移在贴地机位下都会改变脚点的图像 y，
#   但只有纵深位移会改变人的「表观尺度」。躯干长度（肩↔髋的图像像素）就是尺度探针。
#   定义 T_real = T_px / px_per_m(G)，其中 G 是脚点投到的地面点，
#   px_per_m(G) 由相机矩阵 P 把 G 上方 1 m 的点投到图像量出来。
#   人在 G 上站定时 T_real 应当是该人的躯干真实长度（常数）；
#   脚点 y 被竖直运动污染 → G 错 → px_per_m 错 → T_real 跳。
#
#   反过来：给定 T_px 和该人的 T_real 参考值，可沿「躯干 x 所在的竖线」
#   反解出使 T_real 成立的图像 y —— 这是一个不受竖直运动影响的脚点估计（记作 y_scale）。
#
# 本脚本只做测量与原型评估，不改 index.html / app_server.py。
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
sys.path.insert(0, str(ROOT))
import _t_gap_story as S   # noqa: E402  只用它的 kf_* / hungarian / 常量

VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_320'
MAX_STEP, MAX_GAP, MAX_GAP_OCC = S.MAX_STEP, S.MAX_GAP, S.MAX_GAP_OCC

# ---------------- 标定 → 单应 / 相机 ----------------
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
Hg = homography([[0, 0], [CW, 0], [CW, CL], [0, CL]], [nBL, nBR, fBR, fBL])   # 米 -> 归一化图像
Hginv = np.linalg.inv(Hg)                                                    # 归一化图像 -> 米

bl, br = inter(LN['net'], LN['post_l']), inter(LN['net'], LN['post_r'])
tr_, tl_ = inter(LN['net_band'], LN['post_r']), inter(LN['net_band'], LN['post_l'])
Hn = homography([[0, 0], [CW, 0], [CW, 1.55], [0, 1.55]], [bl, br, tr_, tl_])


def camera_from_planes(Hg, Hn):
    col = lambda H, i: np.array([H[0][i], H[1][i], H[2][i]])
    g1, g2, g3 = col(Hg, 0), col(Hg, 1), col(Hg, 2)
    n1, n2, n3 = col(Hn, 0), col(Hn, 1), col(Hn, 2)
    target = 6.70 * g2 + g3
    den = n1 @ n1 + n3 @ n3
    s = (n1 @ g1 + n3 @ target) / den
    p3 = s * n2
    return np.array([[g1[0], g2[0], p3[0], g3[0]],
                     [g1[1], g2[1], p3[1], g3[1]],
                     [g1[2], g2[2], p3[2], g3[2]]])


P = camera_from_planes(Hg, Hn)


def to_ground(nx, ny):
    v = Hginv @ np.array([nx, ny, 1.0])
    return (v[0] / v[2], v[1] / v[2])


def px_per_m(X, Y):
    """地面点 (X,Y) 处，竖直 1 m 在原片上占多少像素。"""
    a = P @ np.array([X, Y, 0.0, 1.0])
    b = P @ np.array([X, Y, 1.0, 1.0])
    return math.hypot((b[0] / b[2] - a[0] / a[2]) * VID_W,
                      (b[1] / b[2] - a[1] / a[2]) * VID_H)


# ---------------- 逐检测特征 ----------------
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
    return tx, b[3] - a, a


def feats(p):
    """返回 dict；任一尺度探针缺关键点时该项为 None。"""
    b, kp = p['bbox'], p['kpts']
    nx, ny, a = foot_v3(p)
    out = {'nx': nx, 'ny': ny, 'a': a * VID_H,
           'bw': (b[2] - b[0]) * VID_W, 'bh': (b[3] - b[1]) * VID_H}
    ok = lambda i: kp[i][2] >= 0.2
    # 躯干竖直长度：肩中点 y - 髋中点 y
    sh = [i for i in (5, 6) if ok(i)]
    hp = [i for i in (11, 12) if ok(i)]
    if sh and hp:
        ys = sum(kp[i][1] for i in sh) / len(sh) * VID_H
        yh = sum(kp[i][1] for i in hp) / len(hp) * VID_H
        out['Tv'] = ys - yh
        out['hip_y'] = yh
        out['sh_y'] = ys
        # 长基线探针：髋 → 脚点的图像距离（基线约 0.9 m，是躯干 0.45 m 的两倍）
        out['Lf'] = ny * VID_H - yh
    else:
        out['Tv'] = None
    # 躯干欧氏长度：|5-11| 与 |6-12| 的均值
    ds = [math.hypot((kp[i][0] - kp[j][0]) * VID_W, (kp[i][1] - kp[j][1]) * VID_H)
          for i, j in ((5, 11), (6, 12)) if ok(i) and ok(j)]
    out['Te'] = (sum(ds) / len(ds)) if ds else None
    # 肩宽
    out['Sw'] = abs(kp[5][0] - kp[6][0]) * VID_W if ok(5) and ok(6) else None
    g = to_ground(nx, ny)
    out['gx'], out['gy'] = g
    out['ppm'] = px_per_m(*g)
    if out['Tv']:
        out['Trv'] = out['Tv'] / out['ppm']      # 躯干真实长度估计（竖直口径）
    if out['Te']:
        out['Tre'] = out['Te'] / out['ppm']
    return out


# ---------------- 追踪（v3 脚点 + 匈牙利 + 卡尔曼 + 包含度遮挡） ----------------
def _inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if (w > 0 and h > 0) else 0.0


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _cont(small, big):
    A = _area(small)
    return _inter(small, big) / A if A > 0 else 0.0


def track(rows):
    active, nid, out = [], 1, []
    for i, row in enumerate(rows):
        t, boxes = row[0], (row[1] or [])
        infos = []
        for p in boxes:
            f = feats(p)
            if not all(map(math.isfinite, (f['gx'], f['gy']))):
                continue
            if f['gx'] < -12 or f['gx'] > 18 or f['gy'] < -12 or f['gy'] > 26:
                continue
            b = p['bbox']
            f['box'] = [b[0] * VID_W, b[1] * VID_H, b[2] * VID_W, b[3] * VID_H]
            f['f'] = (f['gx'], f['gy'])
            f['w'] = (b[2] - b[0]) * 640
            f['h'] = (b[3] - b[1]) * 360
            infos.append(f)

        def gap_limit(tk):
            lb = tk['box']
            for it in infos:
                if _cont(lb, it['box']) >= 0.20:
                    return MAX_GAP_OCC
            return MAX_GAP

        for tk in active:
            S.kf_predict(tk['kf'])
        act = [tk for tk in active if i - tk['last'] <= gap_limit(tk)]
        used = [False] * len(infos)
        cur = []
        if act and infos:
            nT, nD = len(act), len(infos)
            N = max(nT, nD)
            C = [[0.0] * N for _ in range(N)]
            pinfo = [[None] * N for _ in range(N)]
            for r in range(N):
                for c in range(N):
                    if r < nT and c < nD:
                        tk, it = act[r], infos[c]
                        gap = i - tk['last']
                        gl = min(gap, MAX_GAP)
                        step = math.hypot(it['f'][0] - tk['z'][0], it['f'][1] - tk['z'][1])
                        sok = (0.5 <= (it['w'] + 1) / (tk['w'] + 1) <= 2.0 and
                               0.5 <= (it['h'] + 1) / (tk['h'] + 1) <= 2.0)
                        if step > MAX_STEP * gl + 0.05 or not sok:
                            C[r][c] = 1e6
                        else:
                            y, Ss, d2 = S.kf_innovate(tk['kf'], it['f'])
                            C[r][c] = math.sqrt(d2) + 0.2 * step
                            pinfo[r][c] = dict(step=step, gap=gap, y=y, S=Ss)
                    else:
                        C[r][c] = 1e5 if (r < nT or c < nD) else 0.0
            asg = S.hungarian(C)
            for r in range(nT):
                c = asg[r]
                pc = pinfo[r][c] if 0 <= c < nD else None
                if not pc:
                    continue
                tk, it = act[r], infos[c]
                used[c] = True
                S.kf_update(tk['kf'], pc['y'], pc['S'])
                tk['z'], tk['w'], tk['h'], tk['last'], tk['box'] = \
                    it['f'], it['w'], it['h'], i, it['box']
                it2 = dict(it)
                it2['id'] = tk['id']
                it2['step'] = pc['step']
                it2['viol'] = pc['step'] > MAX_STEP * pc['gap'] + 1e-9
                cur.append(it2)
        for j, it in enumerate(infos):
            if used[j]:
                continue
            tk = {'id': nid, 'kf': S.kf_new(it['f'][0], it['f'][1]), 'z': it['f'],
                  'w': it['w'], 'h': it['h'], 'last': i, 'box': it['box']}
            nid += 1
            active.append(tk)
            it2 = dict(it)
            it2['id'] = tk['id']
            it2['step'] = 0.0
            it2['viol'] = False
            cur.append(it2)
        for k in range(len(active) - 1, -1, -1):
            if i - active[k]['last'] > gap_limit(active[k]):
                active.pop(k)
        out.append((t, cur))
    return out


def q(v, p):
    v = sorted(x for x in v if x is not None and math.isfinite(x))
    if not v:
        return float('nan')
    k = min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))
    return v[k]


def main():
    D = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    rows = D['people'][VAR]
    tr = track(rows)
    nbox = sum(len(c) for _, c in tr)
    nid = len({e['id'] for _, c in tr for e in c})
    print('数据集 %s：%d 帧，%d 框，%d 条轨迹' % (VAR, len(rows), nbox, nid))

    # ---- A. 尺度探针的帧间噪声 ----
    pairs = []
    for i in range(1, len(tr)):
        pa = {e['id']: e for e in tr[i - 1][1]}
        for e in tr[i][1]:
            p = pa.get(e['id'])
            if p:
                pairs.append((p, e))
    print('\n=== A. 帧间（同一 ID，相邻帧）相对变化 |Δ|/原值 ===')
    print('%-26s %8s %8s %8s %8s' % ('量', '中位', 'p75', 'p90', 'p99'))
    for nm, key in (('躯干竖直长 Tv', 'Tv'), ('躯干欧氏长 Te', 'Te'),
                    ('肩宽 Sw', 'Sw'), ('框宽 bw', 'bw'), ('框高 bh', 'bh')):
        v = [abs(b[key] - a[key]) / abs(a[key]) for a, b in pairs
             if a.get(key) and b.get(key)]
        print('%-26s %7.2f%% %7.2f%% %7.2f%% %7.2f%%'
              % (nm, q(v, .5) * 100, q(v, .75) * 100, q(v, .90) * 100, q(v, .99) * 100))
    v = [abs(b['ny'] - a['ny']) * VID_H for a, b in pairs]
    print('%-26s %7.2f %7.2f %7.2f %7.2f  (原片 px)'
          % ('脚点 y 位移', q(v, .5), q(v, .75), q(v, .90), q(v, .99)))

    # ---- B. T_real 的稳定性 ----
    print('\n=== B. T_real = T_px / px_per_m(G) 的稳定性 ===')
    print('%-26s %8s %8s %8s %8s' % ('量', '中位', 'p10', 'p90', 'p99-p1'))
    for nm, key in (('Trv（竖直口径, m）', 'Trv'), ('Tre（欧氏口径, m）', 'Tre')):
        v = [e[key] for _, c in tr for e in c if e.get(key)]
        print('%-26s %8.3f %8.3f %8.3f %8.3f'
              % (nm, q(v, .5), q(v, .10), q(v, .90), q(v, .99) - q(v, .01)))
    # 每条轨迹内部的离散度
    byid = {}
    for _, c in tr:
        for e in c:
            if e.get('Trv'):
                byid.setdefault(e['id'], []).append(e['Trv'])
    cv = []
    for k, v in byid.items():
        if len(v) >= 30:
            m = q(v, .5)
            cv.append(q([abs(x - m) / m for x in v], .9))
    print('轨迹内 Trv 相对偏差 p90：中位 %.1f%%，p90 %.1f%%（%d 条 ≥30 帧的轨迹）'
          % (q(cv, .5) * 100, q(cv, .9) * 100, len(cv)))

    # ---- C. 353 / 354 那一例 ----
    print('\n=== C. 353→354（t=11.767→11.800）那例 ===')
    idx = {}
    for i, (t, c) in enumerate(tr):
        if abs(t - 11.767) < 1e-6:
            idx['a'] = i
        if abs(t - 11.800) < 1e-6:
            idx['b'] = i
    A = {e['id']: e for e in tr[idx['a']][1]}
    B = {e['id']: e for e in tr[idx['b']][1]}
    print('  该两帧的检测（640 口径脚点）：')
    for tag, dd in (('353', A), ('354', B)):
        for k in sorted(dd):
            e = dd[k]
            print('    %s #%-3d (%.1f, %.1f)  Tv=%.1f  bh=%.1f  地面(%.2f,%.2f)'
                  % (tag, k, e['nx'] * 640, e['ny'] * 360, e['Tv'] or float('nan'),
                     e['bh'], e['gx'], e['gy']))
    # 按图像位置配对（353/354 之间可能换 ID，ID 配对会漏）
    cand = []
    for ka in A:
        for kb in B:
            if math.hypot((A[ka]['nx'] - B[kb]['nx']) * VID_W,
                          (A[ka]['ny'] - B[kb]['ny']) * VID_H) < 15:
                cand.append((ka, kb))
    if not cand:
        print('  （没配到人）')
    for ka, kb in cand:
        a, b = A[ka], B[kb]
        print('配对 #%d(353) ↔ #%d(354)' % (ka, kb))
        for nm, key, unit, f in (('脚点 y', 'ny', 'px', VID_H),
                                 ('躯干竖直 Tv', 'Tv', 'px', 1.0),
                                 ('躯干欧氏 Te', 'Te', 'px', 1.0),
                                 ('肩宽 Sw', 'Sw', 'px', 1.0),
                                 ('框宽', 'bw', 'px', 1.0),
                                 ('框高', 'bh', 'px', 1.0),
                                 ('px_per_m', 'ppm', 'px/m', 1.0),
                                 ('地面 X', 'gx', 'm', 1.0),
                                 ('地面 Y', 'gy', 'm', 1.0)):
            va, vb = a.get(key), b.get(key)
            if va is None or vb is None:
                continue
            print('  %-14s %9.3f → %9.3f   Δ=%+.3f %s'
                  % (nm, va * f, vb * f, (vb - va) * f, unit))
        dT = (b['Tv'] - a['Tv']) / a['Tv']
        dp = (b['ppm'] - a['ppm']) / a['ppm']
        dg = math.hypot(b['gx'] - a['gx'], b['gy'] - a['gy'])
        print('  闸门判据：躯干长实测变化 %+.3f%%，脚点声称的地面移动要求尺度变化 %+.3f%%'
              % (dT * 100, dp * 100))
        print('  → 残差 %+.3f%%；脚点声称的地面位移 %.3f m（1/30 s → %.0f km/h）'
              % ((dT - dp) * 100, dg, dg * 30 * 3.6))

    # ---- D. 闸门判据的噪声底 ----
    print('\n=== D. 闸门判据：躯干长实测变化 dT vs 脚点声称的尺度变化 dppm ===')
    recs = []
    for a, b in pairs:
        if not (a.get('Tv') and b.get('Tv')):
            continue
        dT = (b['Tv'] - a['Tv']) / a['Tv']
        dp = (b['ppm'] - a['ppm']) / a['ppm']
        dy = (b['ny'] - a['ny']) * VID_H
        dg = math.hypot(b['gx'] - a['gx'], b['gy'] - a['gy'])
        recs.append(dict(dT=dT, dp=dp, r=dT - dp, dy=dy, dg=dg, id=a['id']))
    print('全部帧间对 %d 个' % len(recs))
    print('  |dT|   中位 %.2f%%  p90 %.2f%%  p99 %.2f%%'
          % (q([abs(x['dT']) for x in recs], .5) * 100,
             q([abs(x['dT']) for x in recs], .90) * 100,
             q([abs(x['dT']) for x in recs], .99) * 100))
    print('  |dppm| 中位 %.2f%%  p90 %.2f%%  p99 %.2f%%'
          % (q([abs(x['dp']) for x in recs], .5) * 100,
             q([abs(x['dp']) for x in recs], .90) * 100,
             q([abs(x['dp']) for x in recs], .99) * 100))
    print('  残差 r=dT−dppm：中位 %+.2f%%  |r| 中位 %.2f%%  p90 %.2f%%  p99 %.2f%%'
          % (q([x['r'] for x in recs], .5) * 100,
             q([abs(x['r']) for x in recs], .5) * 100,
             q([abs(x['r']) for x in recs], .90) * 100,
             q([abs(x['r']) for x in recs], .99) * 100))
    # 相关性：真地面移动时 dT 与 dppm 应同向同量级
    dTs = np.array([x['dT'] for x in recs])
    dps = np.array([x['dp'] for x in recs])
    print('  corr(dT, dppm) = %+.3f' % float(np.corrcoef(dTs, dps)[0, 1]))

    print('\n  按脚点 y 帧间位移分档（看闸门在大跳变时能不能判）：')
    print('  %-14s %7s %10s %10s %10s %10s' %
          ('|dy| 档', '样本', '|dppm|中位', '|dT|中位', '|r|中位', '判竖直占比'))
    for lo, hi in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 1e9)):
        sub = [x for x in recs if lo <= abs(x['dy']) < hi]
        if not sub:
            continue
        vert = sum(1 for x in sub if abs(x['dp']) > 2 * max(abs(x['dT']), 0.005))
        print('  %-14s %7d %9.2f%% %9.2f%% %9.2f%% %9.1f%%'
              % ('%g~%g px' % (lo, hi), len(sub),
                 q([abs(x['dp']) for x in sub], .5) * 100,
                 q([abs(x['dT']) for x in sub], .5) * 100,
                 q([abs(x['r']) for x in sub], .5) * 100,
                 100.0 * vert / len(sub)))

    # ---- D3. 换探针：框高 bh（帧间最稳，0.31%）能不能当闸门 ----
    print('\n=== D3. 换探针：框高 bh 当尺度探针 ===')
    for nm, key in (('躯干竖直 Tv', 'Tv'), ('框高 bh', 'bh'), ('框宽 bw', 'bw')):
        rs = []
        for a, b in pairs:
            if not (a.get(key) and b.get(key)):
                continue
            rs.append(((b[key] - a[key]) / a[key]) - (b['ppm'] - a['ppm']) / a['ppm'])
        dv = np.array([((b[key] - a[key]) / a[key]) for a, b in pairs
                       if a.get(key) and b.get(key)])
        dp = np.array([(b['ppm'] - a['ppm']) / a['ppm'] for a, b in pairs
                       if a.get(key) and b.get(key)])
        print('  %-12s |r| 中位 %.2f%%  p90 %.2f%%   corr(d%s, dppm) = %+.3f'
              % (nm, q([abs(x) for x in rs], .5) * 100,
                 q([abs(x) for x in rs], .90) * 100, key,
                 float(np.corrcoef(dv, dp)[0, 1])))

    # ---- D4. 方向性物理门限：只看纵深分量 ----
    print('\n=== D4. 方向性物理门限（纵深分量 0.40 m/帧 = 12 m/s） ===')
    dY = [abs(b['gy'] - a['gy']) for a, b in pairs]
    dX = [abs(b['gx'] - a['gx']) for a, b in pairs]
    dE = [math.hypot(b['gx'] - a['gx'], b['gy'] - a['gy']) for a, b in pairs]
    print('  |Δ地面Y| 中位 %.3f  p90 %.3f  p99 %.3f  max %.3f m'
          % (q(dY, .5), q(dY, .90), q(dY, .99), max(dY)))
    print('  |Δ地面X| 中位 %.3f  p90 %.3f  p99 %.3f  max %.3f m'
          % (q(dX, .5), q(dX, .90), q(dX, .99), max(dX)))
    print('  |Δ地面|  中位 %.3f  p90 %.3f  p99 %.3f  max %.3f m'
          % (q(dE, .5), q(dE, .90), q(dE, .99), max(dE)))
    nY = sum(1 for v in dY if v > 0.40)
    nE = sum(1 for v in dE if v > 0.40)
    print('  纵深超 0.40 m/帧：%d 次（%.2f%%）；欧氏超 0.40：%d 次（%.2f%%）'
          % (nY, 100.0 * nY / len(dY), nE, 100.0 * nE / len(dE)))
    print('  纵深超限但横向没超（%.2f m 内）的：%d 次'
          % (0.40, sum(1 for y, x in zip(dY, dX) if y > 0.40 and x <= 0.40)))

    print('\n=== D2. 独立佐证：脚点 y 尖峰（跳出去又跳回来）占比 ===')
    seq = {}
    for i, (t, c) in enumerate(tr):
        for e in c:
            seq.setdefault(e['id'], {})[i] = e['ny'] * VID_H
    spike = tot = 0
    for k, m in seq.items():
        for i in sorted(m):
            if i - 1 not in m or i + 1 not in m or i + 2 not in m:
                continue
            d1 = m[i] - m[i - 1]
            d2 = m[i + 1] - m[i]
            if abs(d1) < 2.0:
                continue
            tot += 1
            if d1 * d2 < 0 and abs(m[i + 2] - m[i - 1]) < 0.5 * abs(d1):
                spike += 1
    print('  |Δy| ≥ 2 px 的帧间跳变 %d 次，其中 %d 次（%.1f%%）在下一帧反向跳回一半以上'
          % (tot, spike, 100.0 * spike / max(1, tot)))

    # ---- D5. 长基线探针：髋→脚点距离 Lf ----
    print('\n=== D5. 长基线探针：髋→脚点图像距离 Lf（基线 ~0.9 m，躯干的两倍） ===')
    for nm, key in (('躯干 Tv(0.45m)', 'Tv'), ('髋-脚 Lf(0.9m)', 'Lf')):
        dv, dp = [], []
        for a, b in pairs:
            if not (a.get(key) and b.get(key)):
                continue
            dv.append((b[key] - a[key]) / a[key])
            dp.append((b['ppm'] - a['ppm']) / a['ppm'])
        print('  %-16s 帧间噪声中位 %.2f%%  p90 %.2f%%   corr(d%s, dppm) = %+.3f'
              % (nm, q([abs(x) for x in dv], .5) * 100,
                 q([abs(x) for x in dv], .90) * 100, key,
                 float(np.corrcoef(np.array(dv), np.array(dp))[0, 1])))

    # ---- D6. 探针做 5 帧中值平滑后的信噪比 ----
    print('\n=== D6. 探针 5 帧中值平滑后（降噪）vs 脚点声称的尺度变化 ===')
    for nm, key in (('躯干 Tv', 'Tv'), ('髋-脚 Lf', 'Lf'), ('框高 bh', 'bh')):
        ser = {}
        for i, (t, c) in enumerate(tr):
            for e in c:
                if e.get(key):
                    ser.setdefault(e['id'], {})[i] = e[key]
        dv, dp = [], []
        for k, m in ser.items():
            for i in sorted(m):
                if i - 3 not in m or i not in m:
                    continue
                w1 = [m[j] for j in range(i - 2, i + 3) if j in m]
                w0 = [m[j] for j in range(i - 3, i + 2) if j in m]
                if len(w1) < 3 or len(w0) < 3:
                    continue
                s1, s0 = q(w1, .5), q(w0, .5)
                e = next((x for x in tr[i][1] if x['id'] == k), None)
                p = next((x for x in tr[i - 1][1] if x['id'] == k), None)
                if not e or not p:
                    continue
                dv.append((s1 - s0) / abs(s1))
                dp.append((e['ppm'] - p['ppm']) / p['ppm'])
        if len(dv) > 10:
            print('  %-12s 平滑后帧间噪声中位 %.2f%%   corr = %+.3f  (n=%d)'
                  % (nm, q([abs(x) for x in dv], .5) * 100,
                     float(np.corrcoef(np.array(dv), np.array(dp))[0, 1]), len(dv)))

    # ---- D7. 不经追踪门限筛选的原始超限率 ----
    print('\n=== D7. 原始超限率（按图像位置就近配对，不受 MAX_STEP 匹配门限筛选） ===')
    raw = []
    for i in range(1, len(tr)):
        pa = tr[i - 1][1]
        if not pa:
            continue
        for e in tr[i][1]:
            best = min(pa, key=lambda x: math.hypot((x['nx'] - e['nx']) * VID_W,
                                                    (x['ny'] - e['ny']) * VID_H))
            if math.hypot((best['nx'] - e['nx']) * VID_W,
                          (best['ny'] - e['ny']) * VID_H) > 25:
                continue
            raw.append((abs(e['gy'] - best['gy']), abs(e['gx'] - best['gx'])))
    print('  就近配对 %d 对' % len(raw))
    print('  |ΔY| 中位 %.3f  p90 %.3f  p99 %.3f  p99.9 %.3f  max %.3f m'
          % (q([r[0] for r in raw], .5), q([r[0] for r in raw], .90),
             q([r[0] for r in raw], .99), q([r[0] for r in raw], .999),
             max(r[0] for r in raw)))
    for th in (0.20, 0.30, 0.40, 0.60):
        n = sum(1 for r in raw if r[0] > th)
        print('    纵深 ΔY > %.2f m/帧（%.0f km/h）：%d 次（%.3f%%）'
              % (th, th * 30 * 3.6, n, 100.0 * n / len(raw)))
    nx_ = sum(1 for r in raw if r[1] > 0.40)
    print('  对比：横向 ΔX > 0.40 m/帧：%d 次（%.3f%%）' % (nx_, 100.0 * nx_ / len(raw)))


    # ---- E. 竖直运动能造成多大的假地面位移 ----
    print('\n=== E. 竖直位移 → 假地面位移（远区最坏） ===')
    for X, Y in ((3.05, 12.6), (3.05, 10.0), (3.05, 6.7), (3.05, 3.0)):
        g0 = to_ground(*[v for v in (0.7335, 0.6486)])   # 占位，下面按点重算
        # 取该地面点投到图像，再看「抬高 h 米」会被解释成多远的地面位移
        p0 = Hg @ np.array([X, Y, 1.0])
        nx, ny = p0[0] / p0[2], p0[1] / p0[2]
        ppm = px_per_m(X, Y)
        g = to_ground(nx, ny)
        out = []
        for h in (0.05, 0.10, 0.20, 0.30, 0.50):
            q_ = P @ np.array([X, Y, h, 1.0])
            ux, uy = q_[0] / q_[2], q_[1] / q_[2]
            g2 = to_ground(ux, uy)
            out.append('h=%.2fm→%.2fm' % (h, math.hypot(g2[0] - g[0], g2[1] - g[1])))
        print('  地面(%.2f,%.2f) 1m=%.1fpx：%s' % (X, Y, ppm, '  '.join(out)))


if __name__ == '__main__':
    main()
