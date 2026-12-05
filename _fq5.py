# -*- coding: utf-8 -*-
"""频域检测器·可行性验证（三个问题一次问清）。

Q1 候选检测的天花板：光靠音频能不能把 45 拍人标击球全都圈出来？
Q2 信息在 8kHz 以上吗？→ 决定流水线要不要从 16kHz 提到 48kHz
   （48k 和 16k 各算一遍同样特征，直接比）
Q3 频域判别器（前半段学、后半段考）能做到什么检测率/可信度？

另外打印击球与球鞋声的绝对频谱，确认「8kHz 抬升」不是伪迹。
"""
import json
import wave
import numpy as np

CLEAN_END = 175.0
NFFT = 512
HOP = 64
TOL = 0.30
SPLIT = 87.5

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in (d.get('hits_audible') or [])))
A = A[A < CLEAN_END]
print('人标可闻击球 %d 拍' % len(A))


def read_wav(p):
    w = wave.open(p, 'rb')
    n = w.getnframes(); ch = w.getnchannels(); sr = w.getframerate()
    raw = w.readframes(n)
    x = np.frombuffer(raw, dtype='<i2').astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


x48, sr48 = read_wav('sig/clean48_175s.wav')
x16, sr16 = read_wav('sig/clean16_175s.wav')
print('48k: %d 样本  16k: %d 样本' % (len(x48), len(x16)))


def rolling_median(v, win, chunk=4096):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    sv = sliding_window_view(pad, win)[:len(v)]
    out = np.empty(len(v), dtype=np.float32)
    for i in range(0, len(v), chunk):
        out[i:i + chunk] = np.median(sv[i:i + chunk], axis=1)
    return out


def stft(x, sr):
    nf = 1 + (len(x) - NFFT) // HOP
    ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
    SP = (np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)) ** 2).T
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    ft = (np.arange(nf) * HOP + NFFT / 2) / sr
    return SP, f, ft


def bandset(SP, f, ft, sr, nb=26):
    df = HOP / sr
    fmax = min(16000, sr / 2 - 1)
    edges = np.exp(np.linspace(np.log(150), np.log(fmax), nb + 1))
    bidx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(nb)]
    bidx = [b for b in bidx if len(b)]
    BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)
    BG = np.array([rolling_median(BP[b], int(4.0 / df)) for b in range(len(bidx))])
    RISE = BP - BG
    ctr = np.array([np.sqrt(edges[i] * edges[i + 1]) for i in range(len(bidx))])
    return RISE, ctr, edges


SP48, f48, ft48 = stft(x48, sr48)
RISE48, CTR48, ED48 = bandset(SP48, f48, ft48, sr48)
df48 = HOP / sr48
dmean48 = RISE48.mean(0)

SP16, f16, ft16 = stft(x16, sr16)
RISE16, CTR16, ED16 = bandset(SP16, f16, ft16, sr16)
df16 = HOP / sr16
dmean16 = RISE16.mean(0)

# ---------- Q1 候选天花板 ----------
def candidates(dmean, ft, thr=2.0, merge=0.05):
    idx = np.flatnonzero(dmean > thr)
    kept = []
    for p in idx:
        if kept and (ft[p] - ft[kept[-1]]) < merge:
            if dmean[p] > dmean[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    return np.array(kept)


print()
print('=== Q1：候选检测的天花板（阈值越低检测率越高，误报另算）===')
print('阈值  候选数  覆盖的人标击球(45拍)  覆盖率')
for thr in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0):
    c = candidates(dmean48, ft48, thr)
    ct = ft48[c]
    cov = sum(1 for a in A if np.min(np.abs(ct - a)) <= TOL)
    print('%5.1f %7d %14d %10.1f%%' % (thr, len(c), cov, 100 * cov / len(A)))

# ---------- 特征 ----------
def features(t, SP, f, ft, RISE, ctr, df, sr):
    p0 = int(np.argmin(np.abs(ft - t)))
    a = max(0, p0 - int(0.20 / df)); b = min(len(ft), p0 + int(0.20 / df))
    if b - a < 15:
        return None
    pk = a + int(np.argmax(RISE.mean(0)[a:b]))
    a2 = max(0, pk - int(0.05 / df)); b2 = min(len(ft), pk + int(0.13 / df))
    if b2 - a2 < 10:
        return None
    br = RISE[:, a2:b2].max(1)
    pw = SP[:, pk] + 1e-12
    fm = f >= 150
    pf = pw[fm]; ff = f[fm]
    tot = float(pf.sum())
    return dict(t=float(ft[pk]), brvec=br,
                dmean=float(RISE.mean(0)[pk]),
                centroid=float((ff * pf).sum() / tot),
                flat=float(np.exp(np.log(pf).mean()) / pf.mean()),
                pfhf=float(pf[ff >= 4000].sum() / tot),
                loud=float(10 * np.log10(tot + 1e-12)),
                absprof=np.array([10 * np.log10(pf[(ff >= ED[0]) & (ff < 16000)].sum() + 1e-12)
                                  for ED in [None]])[0] if False else None)


cand = candidates(dmean48, ft48, 2.0)
print()
print('候选（48k, 阈值2dB）: %d 个' % len(cand))
F48 = []
for p in cand:
    t = float(ft48[p])
    p0 = int(p)
    a = max(0, p0 - int(0.20 / df48)); b = min(len(ft48), p0 + int(0.20 / df48))
    if b - a < 15:
        continue
    pk = a + int(np.argmax(dmean48[a:b]))
    a2 = max(0, pk - int(0.05 / df48)); b2 = min(len(ft48), pk + int(0.13 / df48))
    br = RISE48[:, a2:b2].max(1)
    F48.append((float(ft48[pk]), br))
T48 = np.array([r[0] for r in F48])
BR48 = np.array([r[1] for r in F48])
distA = np.array([np.min(np.abs(A - t)) for t in T48])
POS = distA <= TOL
NEG = distA > 1.2
print('POS %d   NEG %d' % (POS.sum(), NEG.sum()))


def auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return .5
    v = np.r_[a, b]
    o = np.argsort(v, kind='mergesort'); r = np.empty(len(v)); r[o] = np.arange(1, len(v) + 1)
    s = v[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


print()
print('=== Q2：频带抬升的判别力 —— 48kHz vs 16kHz（流水线现状）===')
print('%-9s %10s %10s %8s | %10s %10s %8s'
      % ('频带Hz', '48k击球', '48k负例', '48kAUC', '16k击球', '16k负例', '16kAUC'))
# 16k 侧：把 48k 候选时刻映射到 16k 帧
BR16 = np.zeros((len(T48), len(CTR16)))
for i, t in enumerate(T48):
    p0 = int(np.argmin(np.abs(ft16 - t)))
    a = max(0, p0 - int(0.20 / df16)); b = min(len(ft16), p0 + int(0.20 / df16))
    if b - a < 15:
        continue
    pk = a + int(np.argmax(dmean16[a:b]))
    a2 = max(0, pk - int(0.05 / df16)); b2 = min(len(ft16), pk + int(0.13 / df16))
    BR16[i] = RISE16[:, a2:b2].max(1)

for i in range(len(CTR48)):
    row = '%-9d %10.2f %10.2f %8.3f' % (int(CTR48[i]), np.median(BR48[POS, i]),
                                         np.median(BR48[NEG, i]), auc(BR48[POS, i], BR48[NEG, i]))
    # 16k 找相近中心频率的带
    j = int(np.argmin(np.abs(CTR16 - CTR48[i])))
    row += ' | %10.2f %10.2f %8.3f' % (np.median(BR16[POS, j]), np.median(BR16[NEG, j]),
                                        auc(BR16[POS, j], BR16[NEG, j]))
    print(row)

print()
print('=== 绝对频谱对照（确认 8kHz 抬升不是伪迹）===')
print('频率Hz   击球(中位)   球鞋0.25-0.5s(中位)   负例(中位)')
pw = SP48 + 1e-12
for hz in (200, 400, 800, 1600, 3200, 6400, 8000, 10000, 12000, 14000, 16000, 18000, 20000):
    m = (f48 >= hz * 0.94) & (f48 < hz * 1.06)
    if not m.any():
        continue
    hit_pk = []
    for a_ in A:
        p0 = int(np.argmin(np.abs(ft48 - a_)))
        lo = max(0, p0 - int(0.20 / df48)); hi = min(len(ft48), p0 + int(0.20 / df48))
        pk = lo + int(np.argmax(dmean48[lo:hi]))
        hit_pk.append(pk)
    hv = np.median([10 * np.log10(pw[m, p].mean() + 1e-12) for p in hit_pk])
    sh = []
    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        p = int(round(t / df48))
        sh.append(10 * np.log10(pw[m, p].mean() + 1e-12))
    nv = np.median([10 * np.log10(pw[m, i].mean() + 1e-12) for i in np.flatnonzero(NEG)])
    print('%7d  %10.1f %17.1f %14.1f' % (hz, hv, np.median(sh), nv))

np.savez('sig/fq5.npz', t=T48, BR48=BR48, BR16=BR16, POS=POS, NEG=NEG,
         CTR48=CTR48, CTR16=CTR16, distA=distA)
print()
print('已存 sig/fq5.npz')
