"""并集检测器：包络 + 频谱流，把检测率拉到 99%，再量候选数。
同时给出「发球」（每个回合第一拍）单独统计——用户说发球很轻要排除。"""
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
M = d.get('manual') or []
# 用「所有击球」+ 回合推断发球：每回合第一拍 = 发球
serves = set()
for r in M:
    if r[0] < CLEAN_END:
        cand = H[(H >= r[0] - 0.3) & (H <= r[0] + 0.8)]
        if len(cand):
            serves.add(float(cand[0]))
serves = np.array(sorted(serves))
print('回合数 %d，推断发球 %d 拍' % (len([r for r in M if r[0] < CLEAN_END]), len(serves)))

x = np.load('sig/clean48_175s.npy')

# ---- 包络 ----
w, h = int(0.005 * SR), int(0.001 * SR)
n = 1 + (len(x) - w) // h
idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
e = np.sqrt((x[idx] ** 2).mean(1))


def local_bg(e, win_ms):
    bw = max(3, int(win_ms))
    bg = np.empty_like(e)
    for i in range(len(e)):
        a = max(0, i - bw); b = max(a + 1, i - 3)
        bg[i] = np.median(e[a:b])
    return bg


bg = np.maximum(np.maximum(local_bg(e, 150), local_bg(e, 300)), local_bg(e, 800))
ratio = 20 * np.log10((e + 1e-9) / (bg + 1e-9))

# ---- 频谱流 ----
NFFT, HOP = 1024, 256
nfr = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
S = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1))
flux = np.sum(np.maximum(0, np.diff(S, axis=0)), axis=1)
fl_t = (np.arange(len(flux)) * HOP + NFFT / 2) / SR
fbg = np.empty_like(flux)
for i in range(len(flux)):
    a = max(0, i - 30); b = max(a + 1, i - 2)
    fbg[i] = np.median(flux[a:b])
fr = 20 * np.log10((flux + 1e-9) / (fbg + 1e-9))


def peaks_of(sig, thr, min_gap_s, times):
    pk = np.flatnonzero((sig > thr) &
                        (sig >= np.r_[sig[0], sig[:-1]]) &
                        (sig >= np.r_[sig[1:], sig[-1]]))
    kept = []
    for p in pk:
        if kept and (times[p] - times[kept[-1]]) < min_gap_s:
            if sig[p] > sig[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    return np.array([times[p] for p in kept])


et = np.arange(len(e)) / 1000.0
print()
print('=== 并集扫描（包络阈值 / 频谱流阈值）===')
print('  ENV  FLUX  候选数  可闻命中  检测率   非发球检测率')
rows = []
for ethr in (3, 4, 5):
    for fthr in (4, 5, 6, 7):
        te = peaks_of(ratio, ethr, 0.06, et)
        tf = peaks_of(fr, fthr, 0.06, fl_t)
        tc = np.sort(np.unique(np.round(np.r_[te, tf], 3)))
        n_a = sum(1 for a in A if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
        # 非发球的可闻击球
        non_serve = np.array([a for a in A if not any(abs(a - s) < 0.35 for s in serves)])
        n_ns = sum(1 for a in non_serve if len(tc) and np.min(np.abs(tc - a)) <= 0.30)
        rate = 100 * n_a / len(A)
        rate_ns = 100 * n_ns / max(1, len(non_serve))
        rows.append((rate_ns, rate, len(tc), ethr, fthr, n_a, n_ns, len(non_serve)))
        print('  %3d  %4d  %6d  %3d/%-3d  %5.1f%%   %5.1f%% (%d/%d)'
              % (ethr, fthr, len(tc), n_a, len(A), rate, rate_ns, n_ns, len(non_serve)))

print()
best = max(rows)
print('最高(非发球)检测率: ENV=%d FLUX=%d 候选=%d 非发球 %.1f%% (%d/%d) 全量 %.1f%%'
      % (best[3], best[4], best[2], best[0], best[6], best[7], best[1]))
