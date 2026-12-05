# -*- coding: utf-8 -*-
"""干净段声纹 v11：波形级精细测量（毫秒级上升沿）。

核心假设：击球 = 冲击（能量从背景到峰值 < 3ms），球鞋摩擦 = 渐强（> 10ms）。
之前所有特征都建立在 8ms 帧上，分辨不出 3ms 与 10ms 的差别，
所以「击球 vs 摩擦」始终分不开。这里直接在 16kHz 原始波形上量。

特征：
  rise_ms   上升沿（背景 → 峰值）毫秒数
  fall_ms   衰减（峰值 → 背景）毫秒数
  punch     (峰值dB - 背景dB) / rise_ms
  onset_dur 超过背景+6dB 的连续时长
  sp_*      起始瞬间(峰值前 2ms ~ 峰值后 6ms)的频谱形状
"""
import json
import wave

import numpy as np

SR = 16000
T_END = 170.0


def load_wav(path):
    with wave.open(path, 'rb') as w:
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    return x / 32768.0


x = load_wav('sig/seg0_200s.wav')
NSEG = int(T_END * SR)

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

T = np.load('sig/c5_ev_t.npy')
core = np.load('sig/c5_core.npy')
F5 = np.load('sig/c5_feats.npy')
NAMES5 = ['snr', 'rise', 'fall', 'dur', 'punch', 'pre_q', 'ring', 'centroid', 'slope', 'lohi', 'hfr',
          'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + ['b%d' % i for i in range(24)]

# ---- 细包络（2ms 滑动 RMS，步长 1ms）----
ENV_SR = 1000
env = np.sqrt(np.convolve(x ** 2, np.ones(32) / 32, mode='same'))
env = env[::16]                                   # 16k -> 1kHz
env_db = 20 * np.log10(env + 1e-8)
NENV = len(env_db)


def refine(t):
    """在事件时刻附近做波形级精修，返回 (起点样本, 峰值样本, 背景dB, 峰值dB)"""
    c = int(round(t * SR))
    lo, hi = max(0, c - int(0.15 * SR)), min(len(x), c + int(0.15 * SR))
    seg = x[lo:hi]
    if len(seg) < 100:
        return None
    pk = int(np.argmax(np.abs(seg)))
    # 背景：峰值前 60ms 的 25% 分位
    pre = seg[max(0, pk - 960):max(1, pk - 32)]
    if len(pre) < 16:
        pre = seg[:16]
    bg = float(np.percentile(np.abs(pre), 25))
    return lo + pk, bg, seg


def wave_feats(t):
    r = refine(t)
    if r is None:
        return None
    pk_i, bg, seg = r
    pk = float(abs(x[pk_i]))
    if pk < 1e-5:
        return None
    # 起点：从 pk_i 往前找包络首次低于 背景+2dB 的位置（往前 100ms 内）
    j0 = max(0, pk_i - 1600)
    e = 20 * np.log10(np.abs(x[j0:pk_i + 1]) + 1e-8)
    thr = 20 * np.log10(bg + 1e-8) + 3
    below = np.flatnonzero(e < thr)
    start_i = j0 + (below[-1] + 1 if len(below) else 0)
    rise_ms = (pk_i - start_i) / SR * 1000.0
    # 衰减：峰后包络跌破 背景+3dB
    j1 = min(len(x), pk_i + 2400)
    e2 = 20 * np.log10(np.abs(x[pk_i:j1]) + 1e-8)
    below2 = np.flatnonzero(e2 < thr)
    fall_ms = (below2[0] / SR * 1000.0) if len(below2) else 150.0
    # 超过 背景+6dB 的连续时长
    thr6 = 20 * np.log10(bg + 1e-8) + 6
    e3 = 20 * np.log10(np.abs(x[pk_i:j1]) + 1e-8)
    above = e3 >= thr6
    dur_ms = 0
    run = 0
    for a in above:
        run = run + 1 if a else 0
        dur_ms = max(dur_ms, run)
    dur_ms = dur_ms / SR * 1000.0
    pk_db = 20 * np.log10(pk + 1e-8)
    bg_db = 20 * np.log10(bg + 1e-8)
    punch = (pk_db - bg_db) / max(rise_ms, 0.5)
    # 起始瞬间谱（峰前 2ms ~ 峰后 6ms）vs 峰前 80ms 背景谱
    a0 = max(0, pk_i - 160)
    a1 = min(len(x), pk_i + 96)
    b0 = max(0, pk_i - 1280)
    b1 = max(1, pk_i - 160)
    w = np.hanning(a1 - a0)
    cur = np.abs(np.fft.rfft(x[a0:a1] * w))
    pre = np.abs(np.fft.rfft(x[b0:b1] * np.hanning(b1 - b0)))
    fc = np.fft.rfftfreq(a1 - a0, 1 / SR)
    fp = np.fft.rfftfreq(b1 - b0, 1 / SR)
    nb = 12
    ef = np.geomspace(180, 7800, nb + 1)

    def band_of(spec, fr):
        out = []
        for i in range(nb):
            mm = (fr >= ef[i]) & (fr < ef[i + 1])
            out.append(float(spec[mm].mean()) if mm.any() else 0.0)
        return np.array(out)

    d = 20 * np.log10((band_of(cur, fc) + 1e-9) / (band_of(pre, fp) + 1e-9))
    bands = d
    return np.concatenate([[pk_db - bg_db, rise_ms, fall_ms, dur_ms, punch,
                            bands.min(), np.percentile(bands, 25), bands[8:].mean(), bands[:4].mean(),
                            bands[8:].mean() - bands[:4].mean(), bands.std()], bands])


rows = []
keep_idx = []
for i, t in enumerate(T):
    f = wave_feats(t)
    if f is None:
        continue
    rows.append(f)
    keep_idx.append(i)
WF = np.array(rows)
keep_idx = np.array(keep_idx)
print('波形级特征 %s，覆盖事件 %d/%d' % (WF.shape, len(keep_idx), len(T)))

WN = ['pk', 'rise_ms', 'fall_ms', 'dur_ms', 'punch', 'bmin', 'bq25', 'bhi', 'blo', 'bhi-blo', 'bstd'] + \
     ['wb%d' % i for i in range(12)]


def auc(p, n):
    p, n = np.asarray(p, float), np.asarray(n, float)
    if not len(p) or not len(n):
        return 0.5
    allv = np.concatenate([p, n])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    rp = ranks[:len(p)].sum()
    return (rp - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


core_k = core[keep_idx]
far_k = np.array([min(np.min(np.abs(eval_set - T[i])), np.min(np.abs(serve_set - T[i]))) > 0.35
                   for i in keep_idx])
print('\n== 波形级单特征 AUC（击球本体 %d vs 远拍 %d）==' % (core_k.sum(), far_k.sum()))
res = []
for i, nm in enumerate(WN):
    res.append((abs(auc(WF[core_k, i], WF[far_k, i]) - 0.5), nm, auc(WF[core_k, i], WF[far_k, i])))
for _, nm, a in sorted(res, reverse=True)[:12]:
    print('  %-10s AUC %.3f' % (nm, a))

print('\n上升沿毫秒数分布：')
print('  击球本体: 中位 %.1f  p25 %.1f p75 %.1f' % (np.median(WF[core_k, 1]),
      np.percentile(WF[core_k, 1], 25), np.percentile(WF[core_k, 1], 75)))
print('  远拍    : 中位 %.1f  p25 %.1f p75 %.1f' % (np.median(WF[far_k, 1]),
      np.percentile(WF[far_k, 1], 25), np.percentile(WF[far_k, 1], 75)))
np.save('sig/c11_wf.npy', WF)
np.save('sig/c11_idx.npy', keep_idx)
