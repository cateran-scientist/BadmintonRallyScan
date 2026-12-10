# 只读实验：人站着不动时，脚点（v3）报多大的假速度？
#
# 用途：用户要的最终目的是用画面判断「发球（四人都几乎不动 → 动起来）」和
#       「死球（有人快速移动 → 没人快速移动）」。这两个判据都吃「速度」。
#       所以要量的是速度噪声，不是位置精度。
#
# 真值来源：不是仿真，是真实素材里的「静止窗口」——
#       用髋中点的图像位置在 ±W 帧窗内去线性趋势后的残差范围判定「这人真的没动」，
#       再看同一个窗口里 v3 脚点换算到地面后报出多大的速度。
#
# 数据：_t_real_tracks_ylp640_256.json（页面 trackRows 原样复刻，追踪号与页面一致）
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_256'
CONF = 0.2
FPS = 30.0
ZH_REF = 0.82          # 髋高参考值（任务书 §38：0.78~0.84 取中）

# ---------------- 相机（与 _t_com_fit.py 同口径） ----------------
st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
KEY = [k for k in st if 'annot.mp4' in k][0]


def _len(l):
    return math.hypot(l['p2'][0] - l['p1'][0], l['p2'][1] - l['p1'][1])


LN = {}
for l in st[KEY]['court']['lines']:
    if l['type'] not in LN or _len(l) > _len(LN[l['type']]):
        LN[l['type']] = l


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
    den = n1 @ n1 + n3 @ n3
    s = (n1 @ g1 + n3 @ target) / den
    p3 = s * n2
    return np.array([[g1[0], g2[0], p3[0], g3[0]],
                     [g1[1], g2[1], p3[1], g3[1]],
                     [g1[2], g2[2], p3[2], g3[2]]])


P = camera_from_planes(Hg, Hn)
M3 = P[:, :3]
C = np.linalg.solve(M3, -P[:, 3])


def ray(nx, ny):
    return np.linalg.solve(M3, np.array([nx, ny, 1.0]))


def at_z(nx, ny, z):
    d = ray(nx, ny)
    return C + (z - C[2]) / d[2] * d


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


def q(v, p):
    return float(np.percentile(v, p * 100)) if len(v) else float('nan')


# ---------------- 轨迹 ----------------
TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

# 每个追踪号一条时间序列
seq = {}
for row in ROWS:
    t = row['t']
    for e in row['dets']:
        kp = e['kpts']
        if kp[11][2] < CONF or kp[12][2] < CONF:
            continue
        hip = ((kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2)
        anL = (kp[15][0], kp[15][1]) if kp[15][2] >= CONF else None
        anR = (kp[16][0], kp[16][1]) if kp[16][2] >= CONF else None
        seq.setdefault(e['id'], []).append({
            't': t, 'foot': (e['ix'], e['iy']), 'hip': hip,
            'anL': anL, 'anR': anR,
        })

for k in seq:
    seq[k].sort(key=lambda d: d['t'])

print('追踪号 %d 个，总检测 %d' % (len(seq), sum(len(v) for v in seq.values())))
print('相机中心 C = (%.2f, %.2f, %.2f) m' % (C[0], C[1], C[2]))

# ---------------- 静止窗口判定 ----------------
# 用髋中点图像位置：±W 帧窗内去线性趋势后残差极差 < STILL_PX ⇒ 这人真的没动。
W = 8
STILL_PX = 6.0


def still_mask(s):
    n = len(s)
    ok = np.zeros(n, bool)
    for i in range(n):
        a, b = max(0, i - W), min(n, i + W + 1)
        if b - a < 2 * W + 1:
            continue
        seg_ = s[a:b]
        ts = np.array([d['t'] for d in seg_])
        if ts[-1] - ts[0] > (2 * W + 2) / FPS:
            continue                      # 中间有断帧，窗口不连续
        hx = np.array([d['hip'][0] for d in seg_]) * VID_W
        hy = np.array([d['hip'][1] for d in seg_]) * VID_H
        A = np.vstack([np.ones(len(ts)), ts - ts.mean()]).T
        rx = hx - A @ np.linalg.lstsq(A, hx, rcond=None)[0]
        ry = hy - A @ np.linalg.lstsq(A, hy, rcond=None)[0]
        if max(np.ptp(rx), np.ptp(ry)) < STILL_PX:
            ok[i] = True
    return ok


# ---------------- 地面速度 ----------------
def ground_speeds(s, key, z):
    """相邻帧的地面速度（m/s）。key: 'foot' 用 v3 脚点；'hip' 用髋中点。"""
    out = []
    for i in range(1, len(s)):
        a, b = s[i - 1], s[i]
        if b['t'] - a['t'] > 1.5 / FPS:
            continue
        pa, pb = a[key], b[key]
        ga = at_z(pa[0], pa[1], z)
        gb = at_z(pb[0], pb[1], z)
        out.append(math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / (b['t'] - a['t']))
    return out


def ankle_low_speeds(s, z=0.08):
    """两踝中点（图像 y 较大 = 更靠近地面那只）换算到地面后的速度。"""
    out = []
    for i in range(1, len(s)):
        a, b = s[i - 1], s[i]
        if b['t'] - a['t'] > 1.5 / FPS:
            continue
        def low(d):
            c = [p for p in (d['anL'], d['anR']) if p]
            if not c:
                return None
            return max(c, key=lambda p: p[1])       # y 大 = 图像下方 = 更贴地
        pa, pb = low(a), low(b)
        if not pa or not pb:
            continue
        ga, gb = at_z(pa[0], pa[1], z), at_z(pb[0], pb[1], z)
        out.append(math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / (b['t'] - a['t']))
    return out


# 只取「静止窗口」内的相邻帧对
def still_pairs(s, ok):
    return [i for i in range(1, len(s))
            if ok[i] and ok[i - 1] and s[i]['t'] - s[i - 1]['t'] <= 1.5 / FPS]


v3_still, hip_still, ank_still = [], [], []
v3_all, hip_all = [], []
n_still_frames = n_frames = 0
for k, s in seq.items():
    ok = still_mask(s)
    n_still_frames += int(ok.sum())
    n_frames += len(s)
    pairs = still_pairs(s, ok)
    for i in pairs:
        a, b = s[i - 1], s[i]
        dt = b['t'] - a['t']
        ga, gb = at_z(a['foot'][0], a['foot'][1], 0.0), at_z(b['foot'][0], b['foot'][1], 0.0)
        v3_still.append(math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / dt)
        ga, gb = at_z(a['hip'][0], a['hip'][1], ZH_REF), at_z(b['hip'][0], b['hip'][1], ZH_REF)
        hip_still.append(math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / dt)
        def low(d):
            c = [p for p in (d['anL'], d['anR']) if p]
            return max(c, key=lambda p: p[1]) if c else None
        pa, pb = low(a), low(b)
        if pa and pb:
            ga, gb = at_z(pa[0], pa[1], 0.08), at_z(pb[0], pb[1], 0.08)
            ank_still.append(math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / dt)
    # 全片对照
    v3_all += ground_speeds(s, 'foot', 0.0)
    hip_all += ground_speeds(s, 'hip', ZH_REF)

print('\n=== §1 静止窗口占多少 ===')
print('  判据：髋中点图像位置 ±%d 帧窗内去趋势残差极差 < %.1f px' % (W, STILL_PX))
print('  静止帧次 %d / %d（%.1f%%）' % (n_still_frames, n_frames,
                                        100.0 * n_still_frames / max(1, n_frames)))
print('  静止窗口内相邻帧对 %d 个' % len(v3_still))

print('\n=== §2 人真的没动时，报出多大的地面速度（m/s） ===')
print('  %-26s %8s %8s %8s %8s %8s' % ('估计量', '中位', 'p90', 'p99', 'max', '>2m/s占比'))
for nm, v in (('v3 脚点（现状）', v3_still),
              ('髋中点（髋高 %.2f）' % ZH_REF, hip_still),
              ('贴地那只踝', ank_still)):
    if not v:
        continue
    over = sum(1 for x in v if x > 2.0)
    print('  %-26s %8.2f %8.2f %8.2f %8.2f %7.1f%%'
          % (nm, q(v, .5), q(v, .9), q(v, .99), max(v), 100.0 * over / len(v)))
print('  参考：走步约 1.5 m/s，小步跑约 3 m/s，交叉步约 3.5 m/s')

print('\n=== §3 全片对照（含真在移动的帧） ===')
print('  %-26s %8s %8s %8s %8s' % ('估计量', '中位', 'p90', 'p99', 'max'))
for nm, v in (('v3 脚点', v3_all), ('髋中点', hip_all)):
    print('  %-26s %8.2f %8.2f %8.2f %8.2f' % (nm, q(v, .5), q(v, .9), q(v, .99), max(v)))

# ---------------- §4 发球前那半秒 ----------------
rallies = []
for k, v in st.items():
    if not isinstance(v, dict):
        continue
    for key_ in ('rallies', 'rally', 'segs', 'segments'):
        if key_ in v and isinstance(v[key_], list):
            for r in v[key_]:
                if isinstance(r, dict):
                    for a_, b_ in (('start', 'end'), ('t0', 't1'), ('a', 'b')):
                        if a_ in r and b_ in r:
                            rallies.append((float(r[a_]), float(r[b_])))
                            break
rallies = sorted(set(rallies))
print('\n=== §4 人标回合 %d 段：回合起点前 0.5 s（发球前，四人应几乎不动）===' % len(rallies))
if rallies:
    pre_v3, pre_hip, pre_cnt = [], [], []
    for (t0, t1) in rallies:
        per_t = {}
        for k, s in seq.items():
            for i in range(1, len(s)):
                a, b = s[i - 1], s[i]
                if not (t0 - 0.5 <= a['t'] < t0):
                    continue
                if b['t'] - a['t'] > 1.5 / FPS:
                    continue
                dt = b['t'] - a['t']
                ga, gb = at_z(a['foot'][0], a['foot'][1], 0.0), at_z(b['foot'][0], b['foot'][1], 0.0)
                sv = math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / dt
                ga, gb = at_z(a['hip'][0], a['hip'][1], ZH_REF), at_z(b['hip'][0], b['hip'][1], ZH_REF)
                sh = math.hypot(gb[0] - ga[0], gb[1] - ga[1]) / dt
                per_t.setdefault(round(a['t'], 3), []).append((sv, sh))
        for tk, lst in per_t.items():
            pre_v3.append(max(x[0] for x in lst))
            pre_hip.append(max(x[1] for x in lst))
            pre_cnt.append(len(lst))
    print('  回合起点前 0.5 s 内共 %d 个帧时刻（每时刻取在场所有人的最大速度）' % len(pre_v3))
    print('  %-26s %8s %8s %8s %8s %8s' % ('估计量', '中位', 'p90', 'p99', 'max', '>2m/s占比'))
    for nm, v in (('v3 脚点', pre_v3), ('髋中点', pre_hip)):
        if not v:
            continue
        over = sum(1 for x in v if x > 2.0)
        print('  %-26s %8.2f %8.2f %8.2f %8.2f %7.1f%%'
              % (nm, q(v, .5), q(v, .9), q(v, .99), max(v), 100.0 * over / len(v)))
    print('  在场人数：中位 %d，最少 %d' % (q(pre_cnt, .5), min(pre_cnt) if pre_cnt else 0))
else:
    print('  （app_state 里没找到回合列表，跳过）')
