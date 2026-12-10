# 只读实验：把「两道门限 + 色度选择」的完整重连规则跑通，量出效果。
#
# 规则（用户提出）：
#   门限 1（跳变）：消失 ID 与出现 ID 的地面位置差 > MAX_STEP × gap
#                   ⇒ 位置关联判不开（物理极限），必须靠色度。
#   门限 2（新人）：出现 ID 首次出现的位置离场边 > v_max × Δt
#                   ⇒ 它不可能是刚从场边走进来的人 ⇒ 一定是场内已在追踪的某个人。
#   Δt = 该事件里「消失 ID 最后一次被看到 → 出现 ID 第一次被看到」的帧数（不是固定 1 帧！）
#   两道都过 ⇒ 逻辑上没有第三种可能 ⇒ 一定是场内已追踪的人，色度只用来选「哪一个」。
#
# 要量的：
#   §1 按 gap 计算 Δt 后，门限 2 排除多少
#   §2 完整规则（两道门限 + 最小角）能重连多少事件、正确率
#   §3 重连后追踪号总数、寿命分布怎么变（这是「不断链」的直接指标）
#   §4 对照：不用门限 2 直接用色度会怎样（会误连谁）
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('P:/tracknet')
VID_W, VID_H = 1920.0, 1080.0
VAR = 'ylp640_256'
CW, CL = 6.10, 13.40
FPS = 30.0
MAX_STEP = 0.40
V_MAX = 8.0                 # 冲刺极限（m/s）；走步 1.5 / 小步跑 3 / 交叉步 3.5
NB, TRIM = 16, 0.12
CHROMA_MAX = 36.0           # §19.4 的 24° 会误拒 24.7%，§40.3 建议 36°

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
    dx = min(g[0], CW - g[0])
    dy = min(g[1], CL - g[1])
    if dx < 0 or dy < 0:
        return 0.0
    return min(dx, dy)


def strip(lab, x0, x1, y0, y1, n=NB, trim=TRIM):
    x0 = max(0, int(round(x0))); x1 = min(int(VID_W) - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(int(VID_H) - 1, int(round(y1)))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    mx = int(round((x1 - x0) * trim))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, 1:3].astype(np.float32)
    prof = sub.mean(axis=1) - 128.0
    yi = np.linspace(0, prof.shape[0] - 1, n)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, prof.shape[0] - 1)
    fr = (yi - lo)[:, None]
    v = (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32).reshape(-1)
    nrm = float(np.linalg.norm(v))
    return (v / nrm).astype(np.float32) if nrm > 1e-6 else None


def ang(v1, v2):
    if v1 is None or v2 is None:
        return None
    c = float(np.dot(v1, v2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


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

# 每个 ID 的首末次出现
first, last = {}, {}
for t in times:
    for d in frame[t]:
        first.setdefault(d['id'], t)
        last[d['id']] = t

# ---------------- 找「消失 → 出现」候选事件（允许 gap ≤ MAX_GAP=8 帧）----------------
MAX_GAP = 8
events = []
for j, tb in enumerate(times):
    if tb <= times[0] + 1e-6:
        continue
    gj = {d['id']: d for d in frame[tb]}
    # tb 帧里「新出现」的 ID
    born = [i for i in tset[tb] if first[i] == tb]
    if not born:
        continue
    # 此前 MAX_GAP 帧内「消失」的 ID（最后出现帧在 tb 之前、且已不在 tb 帧）
    gone = []
    for i, tl in last.items():
        if tl >= tb:
            continue
        gapf = round((tb - tl) * FPS)
        if 1 <= gapf <= MAX_GAP:
            gone.append((i, tl, gapf))
    for jid in born:
        g = gj[jid]['g']
        ed = edge_dist(g)
        for (i, tl, gapf) in gone:
            gi = None
            for d in frame[tl]:
                if d['id'] == i:
                    gi = d['g']
                    break
            if gi is None:
                continue
            dd = math.hypot(gi[0] - g[0], gi[1] - g[1])
            g1 = dd > MAX_STEP * gapf + 0.05          # 门限 1：跳变超物理极限
            g2 = ed > V_MAX * gapf / FPS              # 门限 2：不可能是场边新人
            events.append({'tb': tb, 'tl': tl, 'born': jid, 'gone': i, 'gap': gapf,
                           'dist': dd, 'edge': ed, 'g1': g1, 'g2': g2,
                           'gb': g, 'gi': gi})

print('=== 候选事件（消失 ID × 出现 ID，gap ≤ %d 帧）：%d 个 ===' % (MAX_GAP, len(events)))
print('  门限 1（跳变超极限）通过：%d' % sum(1 for e in events if e['g1']))
print('  门限 2（非场边新人）通过：%d' % sum(1 for e in events if e['g2']))
print('  两道都过：%d' % sum(1 for e in events if e['g1'] and e['g2']))
print('  门限 2 按 gap 分布：')
for gapf in range(1, MAX_GAP + 1):
    sub = [e for e in events if e['gap'] == gapf]
    if sub:
        print('    gap=%d 帧：%3d 个，两道都过 %3d 个，门限 2 门限值 %.3f m'
              % (gapf, len(sub), sum(1 for e in sub if e['g1'] and e['g2']),
                 V_MAX * gapf / FPS))

both = [e for e in events if e['g1'] and e['g2']]
if not both:
    print('（没有通过两道门限的事件）')
    raise SystemExit

# ---------------- 取色度指纹 ----------------
want = sorted({e['tb'] for e in both} | {e['tl'] for e in both})
want_set = set(want)
print('\n需解码 %d 帧算色度…' % len(want))
store = {}
cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
n = 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    t = round(n / fps, 3)
    n += 1
    if t > max(want) + 0.1:
        break
    if t not in want_set:
        continue
    lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
    for d in frame.get(t, []):
        bb = d['bbox']
        s = strip(lab, bb[0] * VID_W, bb[2] * VID_W, bb[1] * VID_H, bb[3] * VID_H)
        if s is not None:
            store[(t, d['id'])] = s
cap.release()
print('取到指纹 %d 个' % len(store))

# ---------------- §2 最小角选择 ----------------
print('\n=== §2 两道门限 + 最小角：能否选中正确的那一个 ===')
ok_sel = tot = 0
own, runner = [], []
for e in both:
    va = store.get((e['tl'], e['gone']))
    vb = store.get((e['tb'], e['born']))
    if va is None or vb is None:
        continue
    tot += 1
    r = ang(va, vb)
    own.append(r)
    # 候选 = tb 帧里所有 ID（排除刚消失的 gone 自己）
    cands = []
    for jj in tset[e['tb']]:
        if jj == e['gone']:
            continue
        v = store.get((e['tb'], jj))
        if v is not None:
            cands.append((ang(va, v), jj))
    cands.sort()
    if cands and cands[0][1] == e['born']:
        ok_sel += 1
    if len(cands) > 1:
        runner.append(cands[1][0])
print('  可评估事件 %d 个' % tot)
print('  本对色度角：中位 %.1f° / p10 %.1f° / p90 %.1f°'
      % (q(own, .5), q(own, .1), q(own, .9)))
print('  次小角（竞争者）：中位 %.1f°' % q(runner, .5))
print('  ★ 最小角选中正确 ID：%d / %d（%.1f%%）'
      % (ok_sel, tot, 100.0 * ok_sel / max(1, tot)))
print('  按绝对阈值 %.0f° 判为同人：%.1f%%' % (CHROMA_MAX, 100.0 * sum(1 for x in own if x <= CHROMA_MAX) / len(own)))

# ---------------- §3 重连后追踪号与寿命 ----------------
print('\n=== §3 重连后「不断链」效果 ===')
life = {i: 0 for i in first}
for t in times:
    for i in tset[t]:
        life[i] += 1
print('  重连前：追踪号 %d 个；寿命中位 %.0f 帧（%.2f s）；寿命 ≤3 帧的短命号 %d 个'
      % (len(life), q(list(life.values()), .5), q(list(life.values()), .5) / FPS,
         sum(1 for v in life.values() if v <= 3)))

# 只对「最小角选中正确」的事件做重连（离线评估用；线上是直接按最小角连）
pairs = {}
for e in both:
    va = store.get((e['tl'], e['gone']))
    vb = store.get((e['tb'], e['born']))
    if va is None or vb is None:
        continue
    cands = []
    for jj in tset[e['tb']]:
        if jj == e['gone']:
            continue
        v = store.get((e['tb'], jj))
        if v is not None:
            cands.append((ang(va, v), jj))
    cands.sort()
    if cands and cands[0][1] == e['born']:
        pairs[e['born']] = e['gone']

# 链式合并：#a→#b、#b→#c 时把 a 也映射到 c
def resolve(i, seen=None):
    seen = seen or set()
    while i in pairs and i not in seen:
        seen.add(i)
        i = pairs[i]
    return i

merged = {i: resolve(i) for i in life}
life2 = {}
for t in times:
    for i in tset[t]:
        k = merged[i]
        life2[k] = life2.get(k, 0) + 1
print('  重连后：追踪号 %d 个；寿命中位 %.0f 帧（%.2f s）；短命号 %d 个'
      % (len(life2), q(list(life2.values()), .5), q(list(life2.values()), .5) / FPS,
         sum(1 for v in life2.values() if v <= 3)))
print('  合并掉 %d 个追踪号' % (len(life) - len(life2)))

# ---------------- §4 对照：不用门限 2 ----------------
print('\n=== §4 对照：只过门限 1（不查场边）会怎样 ===')
only1 = [e for e in events if e['g1']]
print('  只过门限 1 的事件：%d 个（两道都过的是 %d 个）' % (len(only1), len(both)))
rej2 = [e for e in only1 if not e['g2']]
print('  被门限 2 拦下的：%d 个 —— 这些「离场边很近」的新 ID 若是场内人跳变，'
      '它们的消失对象是谁？' % len(rej2))
print('  %-9s %-6s %-8s %6s %9s %9s %9s' % ('时刻', '出现', '消失', 'gap', '位置差m', '离场边m', '地面XY'))
for e in rej2[:20]:
    print('  %-9s #%-5d #%-7d %6d %9.3f %9.3f  (%.2f, %.2f)'
          % (fmt(e['tb']), e['born'], e['gone'], e['gap'], e['dist'], e['edge'],
             e['gb'][0], e['gb'][1]))

print('\n=== §5 353/354 那例（0:11.77 #8→#11）在新规则下 ===')
for e in events:
    if abs(e['tb'] - 11.80) < 0.05 or abs(e['tb'] - 11.83) < 0.05:
        print('  %s 出现 #%d ← 消失 #%d  gap=%d  位置差 %.3f m  离场边 %.3f m  门限1=%s 门限2=%s'
              % (fmt(e['tb']), e['born'], e['gone'], e['gap'], e['dist'], e['edge'],
                 e['g1'], e['g2']))
