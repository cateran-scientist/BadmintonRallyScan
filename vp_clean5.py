# -*- coding: utf-8 -*-
"""干净段（0-170s）声纹流水线 v5：检测 → 特征 → 标注 → 训练 → 评估。

相比 v2/v4 的改动：
  1. 修候选去重 bug（原来用集合 max 当"上一个"，导致同一事件重复收录）
  2. 时域特征改用「自适应背景」：上升时间 / 衰减时间 / 持续时间 / 冲击性
     —— 击球=孤立瞬态，球鞋=持续摩擦，两者在这几个量上完全不同
  3. 事件合并：150ms 内的候选合并为一个（取最强），标签更干净
  4. 正样本定义为「该拍附近最强的一个事件」，负样本 = 远离所有拍的事件
"""
import json
import wave

import numpy as np

SR = 16000
T_END = 170.0
WIN, HOP = 512, 128          # 32ms 窗 / 8ms 步长
NFRAME_END = int(T_END * SR / HOP)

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
serve_set = np.array([h for h in H if h <= T_END and round(h, 3) in firsts])
print('评估集 %d 拍 / 发球 %d 拍 / 总拍 %d' % (len(eval_set), len(serve_set), len(H)))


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
NE = min(nfr, NFRAME_END)


def local_bg(v, win=0.35):
    k = max(1, int(win * SR / HOP))
    out = np.empty(len(v))
    for i in range(len(v)):
        lo = max(0, i - k)
        out[i] = np.median(v[lo:i]) if i > lo else v[lo]
    return out


BG = local_bg(E[:NE])
BGH = local_bg(EH[:NE])
BGL = local_bg(EL[:NE])

# ---------- 候选检测（三通道并集） ----------
raw = []
for v, bg, thr in ((E[:NE], BG, 3.0), (EH[:NE], BGH, 2.0), (EL[:NE], BGL, 3.0)):
    for i in np.flatnonzero((v - bg) > thr):
        raw.append(i)
raw = sorted(raw)
cand = []
for i in raw:
    if not cand or (i - cand[-1]) * HOP / SR > 0.025:      # 修好的去重
        cand.append(i)
print('候选事件 %d 个' % len(cand))

# ---------- 事件合并（150ms 内取能量最强） ----------
ev = []
for i in cand:
    j0, j1 = i, min(NE, i + int(0.10 * SR / HOP))
    j = j0 + int(np.argmax(E[j0:j1])) if j1 > j0 else i
    if ev and (t_fr[j] - ev[-1][0]) < 0.15:
        if E[j] > E[ev[-1][1]]:
            ev[-1] = (t_fr[j], j)
    else:
        ev.append((t_fr[j], j))
ev_t = np.array([e[0] for e in ev])
ev_j = np.array([e[1] for e in ev])
print('合并后事件 %d 个 (%.1f/分钟)' % (len(ev), 60 * len(ev) / T_END))

# ---------- 特征 ----------
NB = 24
ef = np.geomspace(180.0, 7800.0, NB + 1)
bmask = [(freq >= ef[i]) & (freq < ef[i + 1]) for i in range(NB)]
assert all(m.any() for m in bmask)


def feats_at(j):
    bg = float(np.median(E[max(0, j - 30):max(1, j - 8)]))       # 前 320ms-64ms 背景
    pk = float(E[j])
    snr = pk - bg
    # 上升时间：从 j-8 内首次越过 bg+snr/2
    lo = max(0, j - 8)
    seg = E[lo:j + 1]
    thr_up = bg + snr / 2
    idxr = np.flatnonzero(seg >= thr_up)
    rise = ((j - (lo + idxr[0])) * HOP / SR) if len(idxr) else 0.08
    # 衰减时间：峰后首次跌破 bg + snr/4
    hi = min(NE, j + 50)
    seg2 = E[j:hi]
    thr_dn = bg + snr / 4
    idx2 = np.flatnonzero(seg2 < thr_dn)
    fall = (idx2[0] * HOP / SR) if len(idx2) else 0.4
    # 持续时间：高于 bg + 0.3*snr 的总长度
    dur = 0.0
    for s in (slice(max(0, j - 20), j), slice(j, min(NE, j + 50))):
        dur += (E[s] > bg + 0.3 * snr).sum() * HOP / SR
    # 峰前安静度：事件前 100ms 的最高相对背景
    pre_q = float(E[max(0, j - 13):max(1, j - 2)].max() - bg)
    # 峰后余响：峰后仍高于 bg+snr/2 的长度
    ring = 0
    if len(idx2):
        ring = int((E[j:j + idx2[0]] > bg + snr / 2).sum()) * HOP / SR
    # 冲击性：陡峭度 = snr / 上升时间
    punch = snr / max(rise, 0.008)
    # 频谱
    pre = slice(max(0, j - 24), max(1, j - 6))
    d = LS[j:j + 1].mean(0) - LS[pre].mean(0)
    band = np.array([d[m].mean() for m in bmask])
    p = LS[j:j + 1].mean(0)
    pw = 10 ** (p / 10)
    centroid = float((freq * pw).sum() / pw.sum())
    slope = float(np.polyfit(np.log(freq[1:]), p[1:], 1)[0])
    lohi = float(pw[freq <= 500].sum() / max(pw.sum(), 1e-9))
    hfr = float(pw[freq >= 3500].sum() / max(pw.sum(), 1e-9))
    return np.concatenate([[snr, rise, fall, dur, punch, pre_q, ring, centroid, slope, lohi, hfr,
                            band.min(), np.percentile(band, 25),
                            band[20:24].mean(), band[0:6].mean(),
                            band[20:24].mean() - band[0:6].mean(), band.std()],
                           band])


NAMES = ['snr', 'rise', 'fall', 'dur', 'punch', 'pre_q', 'ring', 'centroid', 'slope', 'lohi', 'hfr',
         'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + ['b%d' % i for i in range(NB)]
F = np.array([feats_at(int(j)) for j in ev_j])
np.save('sig/c5_feats.npy', F)
np.save('sig/c5_ev_t.npy', ev_t)

# ---------- 标注 ----------
TOL = 0.35
pos = np.zeros(len(ev_t), bool)
for h in eval_set:
    pos |= np.abs(ev_t - h) <= TOL
pos_serve = np.zeros(len(ev_t), bool)
for h in serve_set:
    pos_serve |= np.abs(ev_t - h) <= TOL
neg = ~pos & ~pos_serve
print('事件 %d：落在评估拍附近 %d，发球附近 %d，远离所有拍 %d'
      % (len(ev_t), pos.sum(), pos_serve.sum(), neg.sum()))
print('评估 38 拍被事件池覆盖：%d' % int(sum(np.any(np.abs(ev_t - h) <= TOL) for h in eval_set)))

print('\n== 正负特征对比（中位 / 击球 vs 远拍）==')
print('%-10s %8s %8s' % ('feature', '击球', '远拍'))
for i, nm in enumerate(NAMES):
    print('%-10s %8.2f %8.2f' % (nm, np.median(F[pos | pos_serve, i]), np.median(F[neg, i])))
np.save('sig/c5_pos.npy', pos)
np.save('sig/c5_pos_serve.npy', pos_serve)
