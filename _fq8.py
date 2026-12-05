# -*- coding: utf-8 -*-
"""同一口径下量三类声音的 8~16kHz 咝声：球鞋摩擦 / 击球 / 邻场噪声。
只算需要的几秒音频，快。
"""
import json
import wave
import numpy as np

NFFT = 512
HOP = 64


def read_wav(p):
    w = wave.open(p, 'rb')
    n = w.getnframes(); ch = w.getnchannels(); sr = w.getframerate()
    x = np.frombuffer(w.readframes(n), dtype='<i2').astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


def spec(x, sr, t0=0.0, t1=None):
    a = int(t0 * sr); b = len(x) if t1 is None else int(t1 * sr)
    y = x[a:b]
    nf = 1 + (len(y) - NFFT) // HOP
    ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
    S = (np.abs(np.fft.rfft(y[ii] * np.hanning(NFFT), axis=1)) ** 2).T
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    df = HOP / sr
    ft = t0 + (np.arange(nf) * HOP + NFFT / 2) / sr
    return S, f, ft, df


def band_rise(S, f, ft, df, lo, hi):
    b = (f >= lo) & (f < hi)
    e = 10 * np.log10(S[b].sum(0) + 1e-12)
    win = int(4.0 / df)
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, e[0]), e, np.full(win // 2, e[-1])]
    bg = np.median(sliding_window_view(pad, win)[:len(e)], axis=1)
    return e - bg


def decay_ms(rise, pk, thr=12.0, lim_ms=250.0):
    n = int(lim_ms / 1000.0 * 1000 / 1)  # placeholder
    return None


x48, SR = read_wav('sig/clean48_175s.wav')
print('采样率 %d Hz（最高能听到 %d Hz）' % (SR, SR // 2))

st = json.load(open('app_state.json', encoding='utf-8'))
K = [k for k in st if k.lower().endswith('annot.mp4')][0]
A = np.array(sorted(float(v) for v in (st[K].get('hits_audible') or [])))
A = A[A < 175.0]

# 球鞋：0.0~1.2s
S, f, ft, df = spec(x48, SR, 0.0, 1.2)
r = band_rise(S, f, ft, df, 8000, 16000)
pk = int(np.argmax(r))
# 衰减：从峰到 -12dB，最长看 400ms
lim = int(0.4 / df)
seg = r[pk:pk + lim]
k = 0
while k < len(seg) - 1 and seg[k] > seg[0] - 12:
    k += 1
shoe_peak, shoe_dec = r[pk], k * df * 1000
print()
print('球鞋摩擦声（你指的 0~0.5s）：8~16kHz 抬升峰值 %.1f dB，衰减到 -12dB 用 %.0f ms'
      % (shoe_peak, shoe_dec))

# 击球：取 6 个分散的拍，各看 ±0.5s
print()
print('击球（随机 8 拍，同一算法）：')
hs, hd = [], []
for a in A[::max(1, len(A) // 8)][:8]:
    S, f, ft, df = spec(x48, SR, max(0, a - 0.5), a + 0.5)
    r = band_rise(S, f, ft, df, 8000, 16000)
    pk = int(np.argmax(r))
    lim = int(0.4 / df)
    seg = r[pk:pk + lim]
    k = 0
    while k < len(seg) - 1 and seg[k] > seg[0] - 12:
        k += 1
    hs.append(r[pk]); hd.append(k * df * 1000)
    print('  %7.2fs  抬升 %5.1f dB  衰减 %4.0f ms' % (a, r[pk], k * df * 1000))
print('  中位：抬升 %.1f dB，衰减 %.0f ms' % (np.median(hs), np.median(hd)))

# 邻场噪声：取几段没人打球的空档（用候选外的安静时刻）
print()
print('邻场噪声（8 段随机空档，同样算法）：')
ns, nd = [], []
empt = []
t = 12.0
while t < 170 and len(empt) < 8:
    if np.min(np.abs(A - t)) > 1.5:
        empt.append(t)
        t += 20
    else:
        t += 1
for a in empt:
    S, f, ft, df = spec(x48, SR, a, a + 1.0)
    r = band_rise(S, f, ft, df, 8000, 16000)
    ns.append(r.max())
print('  8~16kHz 抬升峰值中位 %.1f dB（最高 %.1f）' % (np.median(ns), max(ns)))
