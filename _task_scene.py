# -*- coding: utf-8 -*-
"""击球瞬间画面上发生了什么（基于 sig/scene.npz 重新解码的干净信号）"""
import json
import numpy as np

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
H = np.array(sorted(float(h[0]) if isinstance(h, list) else float(h)
                    for h in st[KEY]['hits']))
D = np.load('sig/scene.npz')
GRID, NEAR, FPS = D['grids'], D['near'], float(D['fps'])
AUD = np.load('sig/audio_peak.npy')
T1 = len(NEAR) / FPS
GY, GX = GRID.shape[1], GRID.shape[2]
print('击球 %d；画面信号 %d 帧（%.1fs）@%gfps；网格 %dx%d；音频 %d 点@100Hz'
      % (len(H), len(NEAR), T1, FPS, GY, GX, len(AUD)))

FT = np.arange(len(NEAR)) / FPS
AT = np.arange(len(AUD)) / 100.0


def at(arr, rate, t0, t1):
    i0, i1 = max(0, int(t0 * rate)), min(len(arr), int(t1 * rate))
    return arr[i0:i1]


rng = np.random.default_rng(7)
cand = np.array([t for t in np.arange(3, T1 - 2, 1.0) if np.min(np.abs(H - t)) > 2.5])
RND = rng.choice(cand, 80, replace=False)

# ---------- 1. 动作时间形状 ----------
OFFS = np.arange(-0.7, 1.21, 0.1)


def shape(ts):
    ws = []
    for t in ts:
        base = float(np.median(at(NEAR, FPS, t - 1.0, t - 0.6)))
        w = np.array([at(NEAR, FPS, t + o - 0.05, t + o + 0.05).mean() for o in OFFS])
        if len(w) < len(OFFS) or np.isnan(w).any():
            continue
        ws.append(np.clip(w - base, 0, None))
    M = np.mean(ws, axis=0)
    return M / max(M.max(), 1e-9), ws


Sh, hs = shape(H)
Sr, rs = shape(RND)
print('\n--- 1) 动作的时间形状（各自归一化；0=按键时刻，按键比击球声晚约0.25s）---')
print('  偏移  ' + ' '.join('%5.1f' % o for o in OFFS))
print('  击球  ' + ' '.join('%5.2f' % v for v in Sh))
print('  随机  ' + ' '.join('%5.2f' % v for v in Sr))
hi = hs
onsets = [OFFS[int(np.argmax(w > 0.5 * w[6:14].max()))] if w[6:14].max() > 0 else 0 for w in hi]
print('  单拍看：动作先于按键 >0.3s 的占 %.0f%%；运动峰落在按键 ±0.2s 内的占 %.0f%%'
      % (100 * np.mean([o <= -0.3 for o in onsets]),
         100 * np.mean([abs(o) <= 0.2 for o in onsets])))

# ---------- 4. 声音 vs 画面 ----------
d_a, d_m = [], []
for t in H:
    a = at(AUD, 100, t - 0.6, t + 0.1)
    if len(a):
        d_a.append((t - 0.6) + np.argmax(a) / 100.0 - t)
    m = at(NEAR, FPS, t - 0.6, t + 0.4)
    if len(m):
        d_m.append((t - 0.6) + np.argmax(m) / FPS - t)
d_a, d_m = np.array(d_a), np.array(d_m)
print('\n--- 4) 时间差（相对按键，负=按键之前）---')
print('  声音峰 中位 %+.2fs (p10 %+.2f p90 %+.2f)' % (np.median(d_a), np.percentile(d_a, 10), np.percentile(d_a, 90)))
print('  运动峰 中位 %+.2fs (p10 %+.2f p90 %+.2f)' % (np.median(d_m), np.percentile(d_m, 10), np.percentile(d_m, 90)))
print('  运动峰−声峰 中位 %+.2fs —— 声音先到，画面动作峰晚约 0.1-0.2s（帧差滞后）' % np.median(d_m - d_a))

# ---------- 2. 位置 ----------
top, top3, nearsh, cents = [], [], [], []
for M in GRID:
    pass
wA, wB = -0.2, 0.6


def win_map(t):
    i0, i1 = max(0, int((t + wA) * FPS)), min(len(GRID), int(np.searchsorted(FT, t + wB, 'right')))
    if i1 <= i0:
        return None
    return GRID[i0:i1].sum(axis=0)


MH = np.array([m for m in (win_map(t) for t in H) if m is not None and m.sum() > 0])
MR = np.array([m for m in (win_map(t) for t in RND) if m is not None and m.sum() > 0])
print('\n--- 2) 动作发生的位置（每拍取能量最高的一格；行0=画面顶，列0=画面左）---')
cnt = np.zeros((GY, GX), int)
for M in MH:
    k = int(np.argmax(M))
    cnt[divmod(k, GX)] += 1
for r in range(GY):
    print('  行%d ' % r + ' '.join('%3d' % v for v in cnt[r]))
nr = int(np.ceil(0.635 * GY))
t3 = lambda M: np.sort(M.ravel())[::-1][:3].sum() / M.sum()
print('  最高格在近场(行>=%d): 击球 %.0f%% / 随机 %.0f%%' % (
    nr, 100 * np.mean([np.argmax(M) // GX >= nr for M in MH]),
    100 * np.mean([np.argmax(M) // GX >= nr for M in MR])))
print('  前3格能量占比: 击球 p50 %.2f / 随机 p50 %.2f' % (np.median([t3(M) for M in MH]), np.median([t3(M) for M in MR])))
cy, cx = np.mgrid[0:GY, 0:GX]
for name, MS in (('击球', MH), ('随机', MR)):
    rs_ = [float((M * cx).sum() / M.sum()) for M in MS]
    cs_ = [float((M * cy).sum() / M.sum()) for M in MS]
    print('  %s 质心: 列(左右) 中位 %.1f 格  行(上下) 中位 %.1f 格' % (name, np.median(rs_), np.median(cs_)))

# ---------- 3. 连续两拍的位置 ----------
tops = [divmod(int(np.argmax(M)), GX) for M in MH]
d_in, d_be = [], []
for i in range(len(H) - 1):
    if i >= len(tops) - 1 or H[i] + 1.2 > T1:
        continue
    (r1, c1), (r2, c2) = tops[i], tops[i + 1]
    dd = float(np.hypot(r1 - r2, c1 - c2))
    if H[i + 1] - H[i] < 1.9:
        d_in.append(dd)
    elif H[i + 1] - H[i] > 3.2:
        d_be.append(dd)
print('\n--- 3) 连续两拍最强动作点的距离（1 格 = 画面宽 1/16 ≈ 40px）---')
print('  同一回合内相邻两拍: n=%d  中位 %.1f 格  p25 %.1f  p75 %.1f  （近=同一人在原地附近击球）'
      % (len(d_in), np.median(d_in), np.percentile(d_in, 25), np.percentile(d_in, 75)))
if d_be:
    print('  回合之间相邻两拍:   n=%d  中位 %.1f 格  （远=位置大挪移）' % (len(d_be), np.median(d_be)))

# ---------- 5. 挥拍-停顿节奏 ----------
def swing(ts):
    out = []
    for t in ts:
        i0 = int((t - 0.45) * FPS)
        i1 = int((t + 0.0) * FPS)
        i2 = int((t + 0.45) * FPS)
        if i0 < 0 or i2 > len(GRID):
            continue
        pre = GRID[i0:i1].sum(axis=0).ravel()
        post = GRID[i1:i2].sum(axis=0).ravel()
        if pre.sum() <= 0 or post.sum() <= 0:
            continue
        out.append(float(1 - np.dot(pre / pre.sum(), post / post.sum())))
    return np.array(out)


print('\n--- 5) 击球前 0.45s 与后 0.45s 动作位置的重合度（1−余弦；0=同一处持续动，1=完全换位置）---')
print('  击球: p50 %.2f   随机: p50 %.2f' % (np.median(swing(H)), np.median(swing(RND))))
