# 只读实验：验证「色度重连」的两道门限是否成立。
#
# 用户提出的规则（本次要验证的）：
#   门限 1（跳变）：消失 ID 与出现 ID 的地面位置差 > 物理极限
#                   ⇒ 位置关联判不开，必须靠色度。
#   门限 2（新人）：出现 ID 首次出现的位置离场边也超过物理极限
#                   ⇒ 它不可能是刚从场边走进来的人 ⇒ 一定是场内已在追踪的某个人。
#   门限 1+2 同时成立 ⇒ 逻辑上没有第三种可能（不是跳变就是噪声），色度只是用来选「哪一个」。
#
# 要量的：
#   §1 新 ID 首次出现的位置离场边距离分布 —— 看是否双峰（场边一堆=真新人，场内一堆=换号）
#   §2 「伴随消失」vs「不伴随消失」两类新 ID 的场边距离对比
#   §3 物理极限速度 v_max 取多少：按 d_edge / v_max 反推「它至少在场外待了多久」
#   §4 门限 2 能排除多少比例的候选，误排除多少
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_256'
CW, CL = 6.10, 13.40          # 球场宽、长（米）；X∈[0,CW]，Y∈[0,CL]
FPS = 30.0
MAX_STEP = 0.40               # trackRows 的硬门（米/帧）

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


nBL, nBR = inter(LN['near'], LN['left']), inter(LN['near'], LN['right'])
fBL, fBR = inter(LN['far'], LN['left']), inter(LN['far'], LN['right'])
Hg = homography([[0, 0], [CW, 0], [CW, CL], [0, CL]], [nBL, nBR, fBR, fBL])
Hi = np.linalg.inv(Hg)


def to_ground(nx, ny):
    p = Hi @ np.array([nx, ny, 1.0])
    return (p[0] / p[2], p[1] / p[2])


def fmt(t):
    return '%d:%05.2f' % (int(t // 60), t - 60 * int(t // 60))


def q(v, p):
    return float(np.percentile(v, p * 100)) if len(v) else float('nan')


def edge_dist(g):
    """到球场矩形边界的距离；在矩形外返回 0（人已经在线外）。"""
    dx = min(g[0], CW - g[0])
    dy = min(g[1], CL - g[1])
    if dx < 0 or dy < 0:
        return 0.0
    return min(dx, dy)


TR = json.load(open(ROOT / ('_t_real_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = TR['rows']

frame = {}
for row in ROWS:
    t = round(row['t'], 3)
    lst = []
    for e in row['dets']:
        bb = e.get('bbox')
        if not bb or len(bb) < 4:
            continue
        g = to_ground(e['ix'], e['iy'])
        if not all(map(math.isfinite, g)):
            continue
        if abs(g[0]) > 20 or g[1] < -15 or g[1] > 30:
            continue
        lst.append({'id': e['id'], 'g': g, 'bbox': bb})
    frame[t] = lst

times = sorted(frame)
tset = {t: {d['id'] for d in frame[t]} for t in times}
print('帧 %d，追踪号 %d 个' % (len(times), len({i for t in times for i in tset[t]})))

# ---------------- §1 新 ID 首次出现 ----------------
first = {}
for t in times:
    for d in frame[t]:
        if d['id'] not in first:
            first[d['id']] = (t, d['g'])

born = []
for tid, (t, g) in sorted(first.items(), key=lambda kv: kv[1][0]):
    if t <= times[0] + 1e-6:
        continue                       # 片头就有的不算「出现」
    k = times.index(t)
    ta = times[k - 1]
    gone = tset[ta] - tset[t]
    ga = {d['id']: d['g'] for d in frame[ta]}
    # 最近的「消失 ID」及其距离
    near = None
    for i in gone:
        dd = math.hypot(ga[i][0] - g[0], ga[i][1] - g[1])
        if near is None or dd < near[1]:
            near = (i, dd)
    born.append({'id': tid, 't': t, 'g': g, 'edge': edge_dist(g),
                 'n_gone': len(gone), 'near': near})

print('\n=== §1 新追踪号首次出现：%d 个（不含片头已有的）===' % len(born))
edges = [b['edge'] for b in born]
print('  离场边距离（m）：p10 %.2f / p25 %.2f / 中位 %.2f / p75 %.2f / p90 %.2f'
      % (q(edges, .1), q(edges, .25), q(edges, .5), q(edges, .75), q(edges, .9)))
print('  就在线外（edge=0）：%d 个（%.1f%%）'
      % (sum(1 for e in edges if e <= 0), 100.0 * sum(1 for e in edges if e <= 0) / len(edges)))

hist = [0] * 13
for e in edges:
    hist[min(12, int(e // 0.25))] += 1
print('  分布（0.25 m 一档，1.25 m 以上合并）：')
for i, c in enumerate(hist):
    if c:
        print('    %4.2f~%4.2f m  %3d  %s' % (i * 0.25, (i + 1) * 0.25, c, '#' * min(50, c)))

# ---------------- §2 伴随消失 vs 不伴随消失 ----------------
withgone = [b for b in born if b['n_gone'] > 0]
nogone = [b for b in born if b['n_gone'] == 0]
print('\n=== §2 两类新 ID 的场边距离 ===')
print('  %-28s %6s %8s %8s %8s %8s' % ('类别', '个数', 'p10', '中位', 'p90', '线外占比'))
for nm, lst in (('伴随某 ID 消失', withgone), ('不伴随任何消失', nogone)):
    e = [b['edge'] for b in lst]
    if not e:
        print('  %-28s %6d' % (nm, 0))
        continue
    print('  %-28s %6d %8.2f %8.2f %8.2f %7.1f%%'
          % (nm, len(e), q(e, .1), q(e, .5), q(e, .9),
             100.0 * sum(1 for x in e if x <= 0) / len(e)))

# ---------------- §3 物理极限：v_max 取多少 ----------------
print('\n=== §3 物理极限速度 v_max 与「至少在场外待了多久」===')
print('  一个新 ID 首次出现在离场边 d 的位置，若它是场外新人，')
print('  必须从线外走到这里，最少用时 d / v_max。')
print('  %-10s %14s %14s %14s' % ('v_max', 'd=0.5m 用时', 'd=1.0m 用时', 'd=2.0m 用时'))
for v in (2.0, 4.0, 6.0, 8.0, 10.0):
    print('  %-10s %13.2f s %13.2f s %13.2f s' % (v, 0.5 / v, 1.0 / v, 2.0 / v))
print('  参考：走步 ≈1.5 m/s、小步跑 ≈3、交叉步 ≈3.5、冲刺极限 ≈8~10 m/s；'
      'MAX_STEP=0.40 m/帧 = %.1f m/s' % (MAX_STEP * FPS))

# ---------------- §4 门限 2 的排除效果 ----------------
print('\n=== §4 门限 2：edge > v_max×Δt 才允许用色度重连 ===')
print('  Δt = 新 ID 出现前「它若是新人，最早可能在场外」的时间窗。')
print('  保守取 Δt = 1 帧（1/30 s）—— 若一帧内能从线外走到 d 之内，才可能是新人。')
print('  %-12s %16s %16s' % ('v_max(m/s)', 'edge 门限(m)', '通过门限的新 ID'))
for v in (2.0, 4.0, 6.0, 8.0, 10.0):
    thr = v / FPS
    ok = [b for b in born if b['edge'] > thr]
    print('  %-12.1f %16.3f %10d / %d' % (v, thr, len(ok), len(born)))

print('\n=== §4b 用「一帧内不可能从线外走到」的最严口径（v_max=8 m/s，Δt=1 帧）===')
thr = 8.0 / FPS
cand = [b for b in born if b['edge'] > thr]
print('  通过门限 2 的新 ID：%d / %d' % (len(cand), len(born)))
print('  其中同时满足门限 1（最近消失 ID 距离 > MAX_STEP×gap）：')
both = []
for b in cand:
    if b['near'] is None:
        continue
    i, dd = b['near']
    gap = 1                                   # 相邻帧事件
    if dd > MAX_STEP * gap + 0.05:
        both.append((b, i, dd))
print('    %d 个' % len(both))
print('  这 %d 个就是「一定是场内已追踪的人」的事件。' % len(both))

print('\n=== §4c 明细（通过两道门限的事件，按时间）===')
print('  %-9s %-6s %-9s %9s %9s %9s' % ('时刻', '出现', '消失', '位置差m', '离场边m', '地面XY'))
for b, i, dd in both[:30]:
    print('  %-9s #%-5d #%-8d %9.3f %9.3f  (%.2f, %.2f)'
          % (fmt(b['t']), b['id'], i, dd, b['edge'], b['g'][0], b['g'][1]))

# ---------------- §5 对照：被门限 2 排除掉的那些 ----------------
print('\n=== §5 被门限 2 排除掉的新 ID（edge ≤ %.3f m）—— 这些才可能是真新人 ===' % thr)
rej = [b for b in born if b['edge'] <= thr]
print('  %d 个，占 %.1f%%' % (len(rej), 100.0 * len(rej) / len(born)))
print('  %-9s %-6s %9s %9s %9s' % ('时刻', '出现', '离场边m', '伴随消失', '地面XY'))
for b in rej[:25]:
    print('  %-9s #%-5d %9.3f %9d  (%.2f, %.2f)'
          % (fmt(b['t']), b['id'], b['edge'], b['n_gone'], b['g'][0], b['g'][1]))
