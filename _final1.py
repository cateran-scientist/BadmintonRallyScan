"""最终检测器 v1：正确的候选合并 + 峰值对齐特征 + 分类器 + 检测率/可信度评估。

修正：之前用 np.unique(round(t,3)) 合并候选，ENV 和 FLUX 两路的时间网格不同，
同一个声音事件被算成 2~4 次（36.56/36.57/36.67/36.68）。现在按时间距离真正合并。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 1024, 256
MF = 512                       # 特征用 10.7ms 窗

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

# ---------- 时频图 ----------
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)).T
ft = (np.arange(nf) * HOP + NFFT / 2) / SR

# 细粒度时频（10.7ms 窗 / 2.7ms 步进）用于峰值对齐
nfm = 1 + (len(x) - MF) // 128
iim = np.arange(MF)[None, :] + 128 * np.arange(nfm)[:, None]
SPm = np.abs(np.fft.rfft(x[iim] * np.hanning(MF), axis=1)).T
ftm = (np.arange(nfm) * 128 + MF / 2) / SR

# ---------- 宽带抬升（12 个 log 频带）----------
f = np.fft.rfftfreq(NFFT, 1 / SR)
NB = 12
ef = np.geomspace(200, 10000, NB + 1)
bidx = [np.flatnonzero((f >= ef[i]) & (f < ef[i + 1])) for i in range(NB)]
bidx = [b for b in bidx if len(b)]
P = 20 * np.log10(SP + 1e-9)          # (nfreq, nfr)
BP = np.array([P[b].mean(0) for b in bidx])      # (NB, nfr)  ← 每个频段的平均 dB


def rolling_bg(v, win):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    return np.median(sliding_window_view(pad, win)[:len(v)], axis=1)


BG = np.array([rolling_bg(BP[b], 800) for b in range(len(bidx))])
RISE = BP - BG
dmean = RISE.mean(0)

# ---------- 候选：宽带抬升的局部极大 + 真正的时间合并 ----------
def local_max_idx(sig, thr, min_gap_s):
    idx = np.flatnonzero((sig > thr) &
                         (sig >= np.r_[sig[0], sig[:-1]]) &
                         (sig >= np.r_[sig[1:], sig[-1]]))
    kept = []
    for p in idx:
        if kept and (ft[p] - ft[kept[-1]]) < min_gap_s:
            if sig[p] > sig[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    return np.array(kept)


cand_idx = local_max_idx(dmean, 3.0, 0.08)
cand_t = ft[cand_idx]
print('候选（宽带抬升>3dB，80ms 合并）: %d 个' % len(cand_t))

# ---------- 特征（峰值对齐）----------
def peak_frame(t, half=0.25):
    i0 = max(0, int((t - half) / (128 / SR)))
    i1 = min(nfm, int((t + half) / (128 / SR)))
    if i1 - i0 < 3:
        return None
    seg = SPm[:, i0:i1]
    return i0 + int(np.argmax(seg.sum(0)))


def wave_feats(tp):
    """峰值对齐后的波形物理量。"""
    half = 0.12
    i0 = max(0, int((tp - half) * SR))
    i1 = min(len(x), int((tp + half) * SR))
    if i1 - i0 < 2000:
        return None
    seg = x[i0:i1]
    w = int(0.0005 * SR)
    env = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, mode='same'))
    pk = int(np.argmax(env))
    pv = env[pk]
    if pv <= 0:
        return None
    lo = pk
    while lo > 0 and env[lo] > 0.10 * pv:
        lo -= 1
    hi = pk
    while hi < len(env) - 1 and env[hi] > 0.10 * pv:
        hi += 1
    j = pk
    while j < len(env) - 1 and env[j] > 0.10 * pv:
        j += 1
    pre = float((env[max(0, pk - int(0.02 * SR)):pk] ** 2).sum())
    post = float((env[pk:pk + int(0.02 * SR)] ** 2).sum())
    return dict(decay_ms=(j - pk) * 1000.0 / SR,
                dur_ms=(hi - lo) * 1000.0 / SR,
                sharp=post / max(pre, 1e-12),
                level=pv)


def spec_feats(tp):
    """峰值对齐后的频谱形状。"""
    a = max(0, int((tp - 0.035) / (128 / SR)))
    b = min(nfm, int((tp + 0.075) / (128 / SR)))
    if b - a < 5:
        return None
    s = SPm[:, a:b]                            # (nfreq, nfr)
    s_db = 20 * np.log10(s + 1e-9)
    s_db = s_db - s_db.max()
    fq = np.fft.rfftfreq(MF, 1 / SR)
    NB2 = 20
    e2 = np.geomspace(150, 12000, NB2 + 1)
    bands = np.array([s_db[(fq >= e2[i]) & (fq < e2[i + 1])].mean()
                      if ((fq >= e2[i]) & (fq < e2[i + 1])).any() else 0.0 for i in range(NB2)])
    pf = s ** 2                                # 功率谱 (nfreq, nfr)
    tot_f = pf.sum(0) + 1e-12                  # 每帧总能量 (nfr,)
    # 取能量最高的那一帧（击球本体）做谱形统计
    kf = int(np.argmax(tot_f))
    pw = pf[:, kf] + 1e-12                     # (nfreq,) 该帧的谱
    centroid = float((fq * pw).sum() / pw.sum())
    flat = float(np.exp(np.log(pw).mean()) / pw.mean())
    tot = float(pw.sum())
    hf = float(pw[fq >= 3500].sum() / tot)
    lf = float(pw[fq < 1200].sum() / tot)
    # 上升沿：从峰值往前 40ms 内的抬升速率
    pre_a = max(0, int((tp - 0.040) / (128 / SR)))
    ramp = float(s_db[:, :max(1, a - pre_a + 1)].mean()) if a > pre_a else 0.0
    return dict(bands=bands, centroid=centroid, flat=flat, hf=hf, lf=lf,
                dmean=float(s_db.mean()), dmax=float(s_db.max()), ramp=ramp)


rows = []
for t in cand_t:
    p = peak_frame(float(t))
    if p is None:
        continue
    tp = float(ftm[p])
    wf = wave_feats(tp); sf = spec_feats(tp)
    if wf is None or sf is None:
        continue
    rows.append((tp, wf, sf))
print('算出特征 %d 个' % len(rows))

TP = np.array([r[0] for r in rows])
DEC = np.array([r[1]['decay_ms'] for r in rows])
DUR = np.array([r[1]['dur_ms'] for r in rows])
SHP = np.array([r[1]['sharp'] for r in rows])
LVL = np.array([r[1]['level'] for r in rows])
CEN = np.array([r[2]['centroid'] for r in rows])
FLT = np.array([r[2]['flat'] for r in rows])
HF = np.array([r[2]['hf'] for r in rows])
LF = np.array([r[2]['lf'] for r in rows])
DME = np.array([r[2]['dmean'] for r in rows])
DMAX = np.array([r[2]['dmax'] for r in rows])
RAMP = np.array([r[2]['ramp'] for r in rows])
BND = np.array([r[2]['bands'] for r in rows])

# ---------- 标签 ----------
distA = np.array([np.min(np.abs(A - t)) for t in TP])
distL = np.array([np.min(np.abs(L - t)) if len(L) else 9.9 for t in TP])
is_hit = distA <= 0.30
is_far = distA > 1.2
print('其中：可闻击球 %d 个，远处(>1.2s) %d 个，紧邻回声 %d 个'
      % (int(is_hit.sum()), int(is_far.sum()), int(((distA > 0.3) & (distA <= 1.2)).sum())))

np.savez('sig/final_feat.npz', t=TP, decay=DEC, dur=DUR, sharp=SHP, level=LVL,
         centroid=CEN, flat=FLT, hf=HF, lf=LF, dmean=DME, dmax=DMAX, ramp=RAMP,
         bands=BND, is_hit=is_hit, is_far=is_far, distA=distA, distL=distL)
print('已存 sig/final_feat.npz')
