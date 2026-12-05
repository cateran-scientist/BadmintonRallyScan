# -*- coding: utf-8 -*-
"""干净段（0-170s）声纹分析 v2：阶段2 分类。

阶段1 结论：
  评估集 38 拍（170s 内 45 拍减去 7 个发球）
  宽带 +6dB 检测 → 160 事件/56.5 个每分钟，其中 33 拍能对上
  声音峰相对按键时刻偏移中位 -0.10s

阶段2 目标：提高候选灵敏度（阈值降到 3dB + 高频通道），再用声纹特征把
  击球声 挑出来，把 球鞋摩擦声 / 落地声 / 人声 / 杂音 挡掉。
"""
import json
import wave

import numpy as np

SR = 16000
T_END = 170.0
HOP = 128
WIN = 512

st = json.load(open('app_state.json', encoding='utf-8'))
ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
H = np.array(sorted(float(h) for h in ent['hits']))
R = [(float(a), float(b)) for a, b in ent['manual']]
firsts = set()
for a, b in R:
    c = [h for h in H if a - 0.3 <= h <= b + 0.3]
    if c:
        firsts.add(round(min(c), 3))
eval_set = np.array([h for h in H if h <= T_END and round(h, 3) not in firsts])
serve_set = np.array([h for h in H if h <= T_END and round(h, 3) in firsts])   # 发球
print('评估集 %d 拍，发球 %d 拍' % (len(eval_set), len(serve_set)))


def load_wav(path):
    with wave.open(path, 'rb') as w:
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    return x / 32768.0


x = load_wav('sig/seg0_200s.wav')
nfr = (len(x) - WIN) // HOP + 1
idx = np.arange(WIN)[None, :] + HOP * np.arange(nfr)[:, None]
fr = x[idx] * np.hanning(WIN)[None, :]
S = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
t_fr = (np.arange(nfr) * HOP + WIN / 2) / SR
freq = np.fft.rfftfreq(WIN, 1.0 / SR)
LS = 10 * np.log10(1 + 1e4 * (S.astype(np.float64) ** 2))
E = LS.mean(1)
EH = LS[:, freq >= 3000].mean(1)
EL = LS[:, freq <= 800].mean(1)
n_end = int(T_END * SR / HOP)


def local_bg(v, win=0.35):
    k = max(1, int(win * SR / HOP))
    out = np.empty(len(v))
    for i in range(len(v)):
        lo = max(0, i - k)
        out[i] = np.median(v[lo:i]) if i > lo else v[lo]
    return out


BG = local_bg(E[:n_end])
BGH = local_bg(EH[:n_end])
BGL = local_bg(EL[:n_end])

# ---- 候选事件池：宽带/高频/低频三通道并集，极灵敏 ----
cand = set()
for v, bg, thr in ((E[:n_end], BG, 3.0), (EH[:n_end], BGH, 2.0), (EL[:n_end], BGL, 3.0)):
    on = np.flatnonzero((v - bg) > thr)
    for i in on:
        if not cand or (i - max(cand)) * HOP / SR > 0.025:
            cand.add(i)
cand = sorted(cand)
print('候选事件池 %d 个 (%.1f/分钟)' % (len(cand), 60 * len(cand) / T_END))

# 每个候选取 100ms 内能量峰
peaks = []
for i in cand:
    j0, j1 = i, min(n_end, i + int(0.10 * SR / HOP))
    j = j0 + int(np.argmax(E[j0:j1])) if j1 > j0 else i
    peaks.append(j)
peaks = np.array(peaks)
ev_t = t_fr[peaks]

# ---- 特征 ----
NB = 24
edges_f = np.geomspace(180.0, 7800.0, NB + 1)
bmask = [(freq >= edges_f[i]) & (freq < edges_f[i + 1]) for i in range(NB)]
assert all(m.any() for m in bmask)


def feats_at(j):
    pre = slice(max(0, j - 24), max(1, j - 6))
    cur = slice(j, j + 1)
    d = LS[cur].mean(0) - LS[pre].mean(0)
    band = np.array([d[m].mean() for m in bmask])
    e0 = E[j - 12] if j >= 12 else E[0]
    pk = E[j]
    lo = max(0, j - 8)
    seg = E[lo:j + 1]
    idxr = np.flatnonzero(seg < pk - 6)
    rise = (len(seg) - 1 - idxr[-1]) * HOP / SR if len(idxr) else 0.05
    hi = min(n_end, j + 40)
    seg2 = E[j:hi]
    idx2 = np.flatnonzero(seg2 < pk - 12)
    fall = idx2[0] * HOP / SR if len(idx2) else 0.2
    dur = 0.0
    for s in (slice(max(0, j - 30), j), slice(j, min(n_end, j + 60))):
        dur += (E[s] > pk - 10).sum() * HOP / SR
    p = LS[cur].mean(0)
    pw = 10 ** (p / 10)
    centroid = float((freq * pw).sum() / pw.sum())
    flat = float(np.exp(np.log(np.maximum(p - p.min() + 1e-3, 1e-3)).mean()))
    slope = float(np.polyfit(np.log(freq[1:]), p[1:], 1)[0])   # 谱斜率 dB/oct
    lohi = float(pw[freq <= 500].sum() / max(pw.sum(), 1e-9))
    hfr = float(pw[freq >= 3500].sum() / max(pw.sum(), 1e-9))
    return np.concatenate([[pk - e0, rise, fall, dur, centroid, flat, slope, lohi, hfr], band])


F = np.array([feats_at(j) for j in peaks])
np.save('sig/clean_feats.npy', F)
np.save('sig/clean_ev_t.npy', ev_t)

# ---- 标注 ----
POS_TOL = 0.40      # 事件峰与击球标记的容差
pos = np.zeros(len(ev_t), bool)
for h in eval_set:
    pos |= np.abs(ev_t - h) <= POS_TOL
pos_serve = np.zeros(len(ev_t), bool)
for h in serve_set:
    pos_serve |= np.abs(ev_t - h) <= POS_TOL
print('事件 %d：命中评估集 %d  命中发球 %d  纯负 %d'
      % (len(ev_t), pos.sum(), pos_serve.sum(), (~pos & ~pos_serve).sum()))
print('评估集 38 拍中被候选池覆盖: %d' % int(sum(np.any(np.abs(ev_t - h) <= POS_TOL) for h in eval_set)))

names = ['snr', 'rise', 'fall', 'dur', 'centroid', 'flat', 'slope', 'lohi', 'hfr'] + \
        ['b%d' % i for i in range(NB)]
print('\n== 正负特征对比（中位）==')
print('%-10s %8s %8s %8s' % ('feature', '击球', '非击球', '差'))
neg = ~pos & ~pos_serve
for i, nm in enumerate(names):
    a, b = np.median(F[pos, i]), np.median(F[neg, i])
    print('%-10s %8.2f %8.2f %8.2f' % (nm, a, b, a - b))

np.save('sig/clean_pos.npy', pos)
np.save('sig/clean_pos_serve.npy', pos_serve)
print('\n已存特征/标签：sig/clean_feats.npy, clean_ev_t.npy, clean_pos.npy')
