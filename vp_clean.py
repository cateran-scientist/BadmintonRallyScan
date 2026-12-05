# -*- coding: utf-8 -*-
"""干净段（0-170s）声纹分析 v1。

用户观察：前 2:50 音频干净，含本场地击球声、落地声、球鞋摩擦声、人声，无邻场击球声。
目标：排除每回合首拍（发球）后，击球检测率 >99%、误报 <1%。

方法：两阶段
  阶段1 事件检测：高灵敏度找出所有"声音事件"（不管是什么）
  阶段2 声纹分类：每个事件提取时域+频域特征，判别击球 / 球鞋 / 落地 / 人声
"""
import json
import wave

import numpy as np

SR = 16000
T_END = 170.0
STATE = 'app_state.json'
WAV = 'sig/seg0_200s.wav'

# ---------------- 数据 ----------------
st = json.load(open(STATE, encoding='utf-8'))
ent = [v for v in st.values() if isinstance(v, dict) and 'annot.mp4' in (v.get('path') or '')][0]
H = np.array(sorted(float(h) for h in ent['hits']))
R = [(float(a), float(b)) for a, b in ent['manual']]

firsts = set()
for a, b in R:
    cand = [h for h in H if a - 0.3 <= h <= b + 0.3]
    if cand:
        firsts.add(round(min(cand), 3))
in_seg = [h for h in H if h <= T_END]
eval_set = [h for h in in_seg if round(h, 3) not in firsts]
print('== 评估集 ==')
print('人标击球总数 %d  170s 内 %d  回合首拍(发球) %d  评估集 %d'
      % (len(H), len(in_seg), len(in_seg) - len(eval_set), len(eval_set)))
print('评估集时刻:', [round(x, 2) for x in eval_set])


def load_wav(path):
    with wave.open(path, 'rb') as w:
        n = w.getnframes()
        x = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32)
    return x / 32768.0


def stft(x, win=256, hop=64):
    n = (len(x) - win) // hop + 1
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(win)[None, :]
    S = np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)
    return S, hop


def logspec(S):
    return 10 * np.log10(1 + 1e4 * (S.astype(np.float64) ** 2))


x = load_wav(WAV)
S, hop = stft(x)
t_fr = (np.arange(len(S)) * hop + 128) / SR
freq = np.fft.rfftfreq(256, 1.0 / SR)
LS = logspec(S)                      # (n, 129) dB
E = LS.mean(1)                       # 宽带能量包络 dB
EH = LS[:, freq >= 3000].mean(1)     # 高频包络
EL = LS[:, freq <= 800].mean(1)      # 低频包络

nfr = len(S)
t_end_fr = int(T_END * SR / hop)

# ---------------- 阶段1：事件检测 ----------------
def detect(Ee, thr_db, bg_win=0.35, min_gap=0.03):
    """相对局部背景中位数超过 thr_db 即为事件起点"""
    k = max(1, int(bg_win * SR / hop))
    bg = np.empty_like(Ee)
    for i in range(len(Ee)):
        lo = max(0, i - k)
        bg[i] = np.median(Ee[lo:i]) if i > lo else Ee[lo]
    d = Ee - bg
    on = np.flatnonzero(d > thr_db)
    ev = []
    for i in on:
        if ev and (i - ev[-1]) * hop / SR < min_gap:
            continue
        ev.append(i)
    return ev, d


for thr in (4.0, 6.0, 8.0):
    ev, d = detect(E[:t_end_fr], thr)
    print('宽带事件检测 阈值+%.0fdB: %d 个事件 (%.1f 个/分钟)' % (thr, len(ev), 60 * len(ev) / T_END))

# 选 6dB 起步
EV, DD = detect(E[:t_end_fr], 6.0)
print('\n采用阈值 +6dB，事件 %d 个' % len(EV))

# ---------------- 对齐分析：击球事件 vs 人标时刻 ----------------
ev_t = t_fr[EV]
# 每个事件取能量局部峰（往后 100ms 内最大）
peaks = []
for i in EV:
    j = i
    k2 = min(nfr, i + int(0.10 * SR / hop))
    seg_e = E[i:k2]
    if len(seg_e):
        j = i + int(np.argmax(seg_e))
    peaks.append(j)
ev_pk_t = t_fr[peaks]

off = []
for h in eval_set:
    cand = ev_pk_t[(ev_pk_t > h - 0.7) & (ev_pk_t < h + 0.5)]
    if len(cand):
        off.append(cand[np.argmin(np.abs(cand - h))] - h)
off = np.array(off)
print('\n== 对齐：声音峰值相对按键时刻的偏移 ==')
print('匹配上 %d/%d 拍，偏移 中位 %.3f  p10 %.3f p90 %.3f  范围 %.2f..%.2f'
      % (len(off), len(eval_set), np.median(off), np.percentile(off, 10),
         np.percentile(off, 90), off.min(), off.max()))
hist, edges = np.histogram(off, bins=np.arange(-0.6, 0.55, 0.05))
for i in range(len(hist)):
    if hist[i]:
        print('   偏移 [%+.2f,%+.2f): %d' % (edges[i], edges[i + 1], hist[i]))

# ---------------- 阶段2：特征 ----------------
NB = 24
FLO, FHI = 200.0, 8000.0
edges_f = np.geomspace(FLO, FHI, NB + 1)
bmask = [(freq >= edges_f[i]) & (freq < edges_f[i + 1]) for i in range(NB)]

FB = 12   # 前背景帧数（12*4ms=48ms）
LEAD = 24  # 事件峰前 24 帧（96ms）作为背景


def feats_at(j):
    """峰值帧 j 的特征"""
    pre = slice(max(0, j - LEAD), max(1, j - 6))
    cur = slice(j, j + 1)
    d = LS[cur].mean(0) - LS[pre].mean(0)
    band = np.array([d[m].mean() for m in bmask])
    # 时域
    e0 = E[j - 12] if j >= 12 else E[0]
    pk = E[j]
    # 上升时间：从峰前 60ms 内找到最后一次低于 (pk-6dB) 的位置
    lo = max(0, j - 15)
    seg = E[lo:j + 1]
    idx = np.flatnonzero(seg < pk - 6)
    rise = (len(seg) - 1 - idx[-1]) * hop / SR if len(idx) else 0.05
    # 衰减时间：峰后降到 pk-12dB
    hi = min(nfr, j + 40)
    seg2 = E[j:hi]
    idx2 = np.flatnonzero(seg2 < pk - 12)
    fall = (idx2[0] * hop / SR) if len(idx2) else 0.2
    # 持续时间：高于 pk-10dB 的总长度
    dur = 0.0
    for s in (slice(max(0, j - 30), j), slice(j, min(nfr, j + 60))):
        w = E[s] > pk - 10
        dur += w.sum() * hop / SR
    centroid = float((freq * (10 ** (LS[cur].mean(0) / 10))).sum() / (10 ** (LS[cur].mean(0) / 10)).sum())
    flat = float(np.exp(np.log(np.maximum(LS[cur].mean(0) - LS[cur].mean(0).min() + 1e-3, 1e-3)).mean()))
    return np.concatenate([[pk - e0, rise, fall, dur, centroid, flat], band])


F = np.array([feats_at(j) for j in peaks])
np.save('sig/clean_feats.npy', F)
np.save('sig/clean_ev_t.npy', ev_pk_t)
print('\n特征矩阵', F.shape, '已存 sig/clean_feats.npy')
