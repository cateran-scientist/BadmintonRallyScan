"""峰值对齐的声纹对比：击球 vs 球鞋 vs 其它。

要点：
1. 每个事件先在自己的 ±0.5s 窗口里找能量峰值并对齐 —— 消除标注时刻 ±0.3s 误差的影响；
2. 用对数频率谱（更接近听觉），比较各类事件的平均谱形；
3. 同时量波形级的「起振时间」和「衰减时间」（48kHz 分辨率，冲击 vs 摩擦的物理本质）。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
NFFT = 512          # 10.7ms 窗
HOP = 128           # 2.7ms 步进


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

# ---------- 逐帧时频图（幅度）----------
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)).T   # (nfreq, nfr)
f = np.fft.rfftfreq(NFFT, 1 / SR)
ft = (np.arange(nf) * HOP + NFFT / 2) / SR
print('时频图 %s  帧间隔 %.1f ms' % (SP.shape, HOP / SR * 1000))

# 对数频率轴：32 个 mel 风格频带
NB = 32
fmin, fmax = 150, 14000
lo, hi = np.log(fmin), np.log(fmax)
edges = np.exp(np.linspace(lo, hi, NB + 1))
bidx = []
for i in range(NB):
    m = (f >= edges[i]) & (f < edges[i + 1])
    if m.any():
        bidx.append(np.flatnonzero(m))
print('频带 %d 个（log 分布）' % len(bidx))

BP = np.array([SP[idx].sum(0) for idx in bidx])          # (NB, nfr) 能量
BPl = 10 * np.log10(BP + 1e-12)


def peak_align(t, half=0.30):
    """在 ±half 内找能量峰值帧，返回对齐后的谱（峰值前 40ms ~ 后 100ms）"""
    i0 = max(0, int((t - half) / (HOP / SR)))
    i1 = min(nf, int((t + half) / (HOP / SR)))
    if i1 - i0 < 3:
        return None
    seg = BP[:, i0:i1]
    p = i0 + int(np.argmax(seg.sum(0)))
    a = max(0, p - int(0.040 / (HOP / SR)))
    b = min(nf, p + int(0.100 / (HOP / SR)))
    if b - a < 5:
        return None
    s = BPl[:, a:b]
    s = s - s.max()                 # 归一化到 0 dB 峰值
    return s


# ---------- 波形级：起振 / 衰减时间 ----------
def wave_shape(t, half=0.30):
    i0 = max(0, int((t - half) * SR))
    i1 = min(len(x), int((t + half) * SR))
    if i1 - i0 < 1000:
        return None
    seg = x[i0:i1]
    # 找到局部峰值（绝对值最大）
    pk = int(np.argmax(np.abs(seg)))
    # 起振：10% → 90% 峰值（用 0.5ms 滑动 RMS）
    w = int(0.0005 * SR)
    if len(seg) < 2 * w:
        return None
    env = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, mode='same'))
    peak_v = env[pk]
    if peak_v <= 0:
        return None
    lo = pk
    while lo > 0 and env[lo] > 0.1 * peak_v:
        lo -= 1
    hi = pk
    while hi < len(env) - 1 and env[hi] > 0.1 * peak_v:
        hi += 1
    # 10%→90% 上升沿
    i90 = pk
    while i90 > 0 and env[i90] > 0.9 * peak_v:
        i90 -= 1
    attack_ms = (pk - i90) * 1000.0 / SR
    # 衰减：峰值后降到 10% 的时间
    j = pk
    while j < len(env) - 1 and env[j] > 0.1 * peak_v:
        j += 1
    decay_ms = (j - pk) * 1000.0 / SR
    # 冲击性：峰前 20ms 能量 / 峰后 20ms 能量
    pre = float((env[max(0, pk - int(0.02 * SR)):pk] ** 2).sum())
    post = float((env[pk:pk + int(0.02 * SR)] ** 2).sum())
    return dict(attack_ms=attack_ms, decay_ms=decay_ms,
                sharpness=post / max(pre, 1e-12),
                dur_ms=(hi - lo) * 1000.0 / SR)


# ---------- 收集样本 ----------
def collect(times, label, exclude_hits=True):
    specs, wavs = [], []
    for t in times:
        if exclude_hits and label != 'HIT':
            if len(A) and np.min(np.abs(A - t)) < 0.6:
                continue
        s = peak_align(t)
        w = wave_shape(t)
        if s is None or w is None:
            continue
        specs.append(s); wavs.append(w)
    return specs, wavs


hit_s, hit_w = collect(A, 'HIT', exclude_hits=False)

# 球鞋：用户锚点 0.2-0.7s 附近 + 视频里远处的强事件
shoe_s, shoe_w = [], []
for t in (0.25, 0.35, 0.45, 0.55):
    s = peak_align(t); w = wave_shape(t)
    if s is not None and w is not None:
        shoe_s.append(s); shoe_w.append(w)

# 远处强事件当"其它干扰"参考
z = np.load('sig/candfeat.npz', allow_pickle=True)
T = z['t']; dmax = z['dmax']
dist = np.array([np.min(np.abs(A - t)) for t in T])
far = np.flatnonzero((dist > 1.2) & (dmax > 30))[:200]
oth_s, oth_w = [], []
for i in far:
    s = peak_align(float(T[i])); w = wave_shape(float(T[i]))
    if s is not None and w is not None:
        oth_s.append(s); oth_w.append(w)

print()
print('样本数: 击球 %d  球鞋(锚点) %d  其它干扰 %d' % (len(hit_s), len(shoe_s), len(oth_s)))


def med_wave(name, W):
    if not W:
        return
    print('  %-8s 起振 %5.1fms  衰减 %6.1fms  峰前后比 %6.2f  持续 %6.1fms'
          % (name, np.median([w['attack_ms'] for w in W]),
             np.median([w['decay_ms'] for w in W]),
             np.median([w['sharpness'] for w in W]),
             np.median([w['dur_ms'] for w in W])))


print()
print('=== 波形级物理特征（中位数）===')
med_wave('击球', hit_w)
med_wave('球鞋锚点', shoe_w)
med_wave('其它干扰', oth_w)

print()
print('=== 平均频谱（峰值对齐，归一化到 0dB；每行打印 32 个 log 频带）===')
for name, S in (('击球', hit_s), ('球鞋锚点', shoe_s), ('其它干扰', oth_s)):
    if not S:
        continue
    L = min(s.shape[1] for s in S)
    M = np.mean([s[:, :L] for s in S], axis=0)
    print('%-10s' % name, ' '.join('%5.1f' % v for v in M.mean(1)))

print()
print('=== 击球 vs 球鞋 的逐频带差（dB）===')
if hit_s and shoe_s:
    Lh = min(s.shape[1] for s in hit_s); Ls = min(s.shape[1] for s in shoe_s)
    Mh = np.mean([s[:, :Lh] for s in hit_s], axis=0).mean(1)
    Ms = np.mean([s[:, :Ls] for s in shoe_s], axis=0).mean(1)
    print('  频带中心:', ' '.join('%5d' % int(np.sqrt(edges[i] * edges[i + 1])) for i in range(NB)))
    print('  击球   :', ' '.join('%5.1f' % v for v in Mh))
    print('  球鞋   :', ' '.join('%5.1f' % v for v in Ms))
    print('  差(击-鞋):', ' '.join('%5.1f' % v for v in (Mh - Ms)))
    # 找差异最大的频带
    dif = Mh - Ms
    k = int(np.argmax(dif))
    print('  最大正差在频带 %d（中心 %.0f Hz，差 %+.1f dB）' % (k, np.sqrt(edges[k] * edges[k + 1]), dif[k]))

np.savez('sig/align.npz', edges=edges,
         hit=np.array(hit_s), shoe=np.array(shoe_s), oth=np.array(oth_s),
         hitw=hit_w, shoew=shoe_w, othw=oth_w)
