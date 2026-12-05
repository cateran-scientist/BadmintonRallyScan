"""新思路：不用通用起音检测器，改用「宽带抬升」直接找击球。

依据：击球本体 dmean（各频段抬升的平均）= 11.6dB，远处干扰（球鞋/人声/观众）= -0.03dB。
击球是全频段同时跳变的瞬态；干扰只在局部频段抬升。这比"响不响"更本质。

同时用 0~0.5s 那个用户确认的响亮球鞋声做锚点检验。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 1024, 256      # 21ms 窗 / 5ms 步进

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
H = H[H < CLEAN_END]
L = np.array(sorted(float(x) for x in d.get('landings') or []))
L = L[L < CLEAN_END]

x = np.load('sig/clean48_175s.npy')
nfr = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
S = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1))   # (nfr, nfreq)
ft = (np.arange(nfr) * HOP + NFFT / 2) / SR
f = np.fft.rfftfreq(NFFT, 1 / SR)

# 频段划分（用 1/3 倍频程，12 段）
NB = 12
ef = np.geomspace(200, 10000, NB + 1)
bidx = []
for i in range(NB):
    m = (f >= ef[i]) & (f < ef[i + 1])
    if m.any():
        bidx.append(np.flatnonzero(m))
print('频段数 %d' % len(bidx))

# 每频段的功率谱（dB）
P = 20 * np.log10(S + 1e-9)
BP = np.array([P[:, idx].mean(1) for idx in bidx])       # (NB, nfr)

# 本底：每频段自己的时间中位（滑动 4s 窗）
def rolling_bg(v, win):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    return np.median(sliding_window_view(pad, win)[:len(v)], axis=1)


BG = np.array([rolling_bg(BP[b], 800) for b in range(len(bidx))])   # 4s 窗
RISE = BP - BG                                                   # (NB, nfr) 各频段抬升 dB

dmean = RISE.mean(0)                    # 平均抬升（宽带强度）
dmax = RISE.max(0)                      # 最强频段
nband = (RISE > 6).sum(0)               # 有多少频段同时跳变 >6dB
dmin = RISE.min(0)                      # 最弱频段（真正的宽带指标）

print()
print('=== 宽带指标在各类事件上的分布 ===')
def at(t):
    i = int(np.argmin(np.abs(ft - t)))
    return i

# 人标可闻击球处
rows = []
for a in A:
    i = at(a)
    rows.append((dmean[i], dmax[i], nband[i], dmin[i]))
rows = np.array(rows)
print('可闻击球处: dmean 中位 %.1f  dmax 中位 %.1f  nband 中位 %.0f  dmin 中位 %.1f'
      % (np.median(rows[:, 0]), np.median(rows[:, 1]), np.median(rows[:, 2]), np.median(rows[:, 3])))

# 球鞋锚点 0.2-0.7s
for t in (0.25, 0.35, 0.45, 0.55):
    i = at(t)
    print('球鞋锚点 t=%.2f: dmean %.1f  dmax %.1f  nband %.0f  dmin %.1f'
          % (t, dmean[i], dmax[i], nband[i], dmin[i]))

print()
print('=== 用 dmean 阈值直接找候选（不做起音检测）===')
print('  阈值  候选数  可闻命中  检测率   远处干扰(>0.8s外)误纳')
for thr in (2, 3, 4, 5, 6, 7, 8, 10):
    sel = np.flatnonzero(dmean > thr)
    # 局部极大 + 60ms 合并
    kept = []
    for p in sel:
        if kept and (ft[p] - ft[kept[-1]]) < 0.06:
            if dmean[p] > dmean[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    tc = ft[np.array(kept)]
    n_a = sum(1 for a in A if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
    dist = np.array([np.min(np.abs(A - t)) if len(A) else 9.9 for t in tc])
    n_far = int((dist > 0.8).sum())
    print('  %4d  %6d  %3d/%d  %5.1f%%   %d' % (thr, len(tc), n_a, len(A), 100 * n_a / len(A), n_far))

print()
print('=== 用 dmin（最弱频段抬升）——真正的宽带判据 ===')
print('  阈值  候选数  可闻命中  检测率')
for thr in (0, 1, 2, 3, 4, 5, 6):
    sel = np.flatnonzero(dmin > thr)
    kept = []
    for p in sel:
        if kept and (ft[p] - ft[kept[-1]]) < 0.06:
            if dmin[p] > dmin[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    tc = ft[np.array(kept)]
    n_a = sum(1 for a in A if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
    print('  %4d  %6d  %3d/%d  %5.1f%%' % (thr, len(tc), n_a, len(A), 100 * n_a / len(A)))

print()
print('=== dmin + dmean 联合 ===')
print('  dmin>  dmean>  候选数  可闻命中  检测率')
for tmin in (0, 1, 2, 3):
    for tmean in (3, 5, 7):
        sel = np.flatnonzero((dmin > tmin) & (dmean > tmean))
        kept = []
        for p in sel:
            if kept and (ft[p] - ft[kept[-1]]) < 0.06:
                if dmean[p] > dmean[kept[-1]]:
                    kept[-1] = p
            else:
                kept.append(p)
        tc = ft[np.array(kept)]
        n_a = sum(1 for a in A if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
        print('  %5d  %6d  %6d  %3d/%d  %5.1f%%' % (tmin, tmean, len(tc), n_a, len(A), 100 * n_a / len(A)))

np.savez('sig/broad.npz', ft=ft, dmean=dmean, dmax=dmax, nband=nband, dmin=dmin, RISE=RISE)
