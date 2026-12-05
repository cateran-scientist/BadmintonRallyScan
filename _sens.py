"""起音检测器灵敏度扫描：目标是在可闻击球上检测率 >99%，
同时候选数不要爆炸（后面还要靠分类器压可信度）。"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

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

# ---- 5ms 窗 / 1ms 步进的 RMS 包络 ----
w, h = int(0.005 * SR), int(0.001 * SR)
n = 1 + (len(x) - w) // h
idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
e = np.sqrt((x[idx] ** 2).mean(1))

# ---- 局部背景：多个尺度（0.15s / 0.30s / 0.8s）的中位，取「最保守的抬升」----
def local_bg(e, win_ms):
    bw = max(3, int(win_ms))
    bg = np.empty_like(e)
    for i in range(len(e)):
        a = max(0, i - bw)
        b = max(a + 1, i - 3)
        bg[i] = np.median(e[a:b])
    return bg

bg_s = local_bg(e, 150)
bg_m = local_bg(e, 300)
bg_l = local_bg(e, 800)
bg = np.maximum(np.maximum(bg_s, bg_m), bg_l)      # 保守本底
ratio = 20 * np.log10((e + 1e-9) / (bg + 1e-9))

print('=== 起音检测器灵敏度扫描（多尺度保守本底）===')
print('  阈值dB  候选数   命中可闻  检测率   命中所有击球')
best = None
for thr in (4, 5, 6, 7, 8, 9, 10, 11, 12):
    # 局部极大值 + 最小间隔
    peak = np.flatnonzero((ratio > thr) &
                           (ratio >= np.r_[ratio[0], ratio[:-1]]) &
                           (ratio >= np.r_[ratio[1:], ratio[-1]]))
    # 合并 60ms 内的多个峰
    kept = []
    for p in peak:
        if kept and (p - kept[-1]) < 60:
            if ratio[p] > ratio[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    tc = np.array(kept) / 1000.0
    n_a = sum(1 for a in A if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
    n_h = sum(1 for a in H if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
    rate = 100 * n_a / len(A)
    print('  %5.1f  %6d   %3d/%d   %5.1f%%   %3d/%d'
          % (thr, len(tc), n_a, len(A), rate, n_h, len(H)))
    if best is None or rate > best[0]:
        best = (rate, thr, len(tc), n_a, n_h)
print('\n最高检测率: 阈值 %.0f dB  候选 %d 个  可闻 %d/%d (%.1f%%)  所有击球 %d/%d'
      % (best[1], best[2], best[3], len(A), best[0], best[4], len(H)))

# ---- 换一种起音检测：频谱流（spectral flux）----
print()
print('=== 对照：频谱流起音检测 ===')
NFFT, HOP = 1024, 256
nf = 1
seg = x[:NFFT + HOP * (len(x) - NFFT) // HOP]
nfr = 1 + (len(seg) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
S = np.abs(np.fft.rfft(seg[ii] * np.hanning(NFFT), axis=1))
flux = np.sum(np.maximum(0, np.diff(S, axis=0)), axis=1)
fl_t = (np.arange(len(flux)) * HOP + NFFT / 2) / SR
fbg = np.empty_like(flux)
for i in range(len(flux)):
    a = max(0, i - 30); b = max(a + 1, i - 2)
    fbg[i] = np.median(flux[a:b])
fr = 20 * np.log10((flux + 1e-9) / (fbg + 1e-9))
for thr in (6, 8, 10, 12, 14):
    peak = np.flatnonzero((fr > thr) &
                           (fr >= np.r_[fr[0], fr[:-1]]) &
                           (fr >= np.r_[fr[1:], fr[-1]]))
    kept = []
    for p in peak:
        if kept and (p - kept[-1]) * HOP / SR < 0.06:
            if fr[p] > fr[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    tc = fl_t[np.array(kept)] if kept else np.array([])
    n_a = sum(1 for a in A if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
    print('  阈值%2ddB  候选%5d  命中可闻 %2d/%d (%.0f%%)'
          % (thr, len(tc), n_a, len(A), 100 * n_a / len(A)))
