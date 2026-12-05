"""验证「衰减时间 + 持续时间」作为击球判据的可分性。

物理依据：
  击球 = 碰撞 → 能量在 20ms 内衰减完（持续的衰减尾巴）
  球鞋 = 摩擦 → 能量缓慢释放，可持续 100~200ms
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
NFFT = 512
HOP = 128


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
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nfr := nf)[:, None]
SP = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)).T
ft = (np.arange(nf) * HOP + NFFT / 2) / SR


def peak_align(t, half=0.30):
    i0 = max(0, int((t - half) / (HOP / SR)))
    i1 = min(nf, int((t + half) / (HOP / SR)))
    if i1 - i0 < 3:
        return None
    seg = SP[:, i0:i1]
    p = i0 + int(np.argmax(seg.sum(0)))
    return p


def wave_shape(t, half=0.30):
    i0 = max(0, int((t - half) * SR))
    i1 = min(len(x), int((t + half) * SR))
    if i1 - i0 < 1000:
        return None
    seg = x[i0:i1]
    pk = int(np.argmax(np.abs(seg)))
    w = int(0.0005 * SR)
    env = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, mode='same'))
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
    i90 = pk
    while i90 > 0 and env[i90] > 0.90 * pv:
        i90 -= 1
    pre = float((env[max(0, pk - int(0.02 * SR)):pk] ** 2).sum())
    post = float((env[pk:pk + int(0.02 * SR)] ** 2).sum())
    return dict(attack_ms=(pk - i90) * 1000.0 / SR,
                decay_ms=(j - pk) * 1000.0 / SR,
                sharpness=post / max(pre, 1e-12),
                dur_ms=(hi - lo) * 1000.0 / SR,
                peak=pv)


# ---- 候选（ENV=3/FLUX=4 并集，用之前的）----
z = np.load('sig/candfeat.npz', allow_pickle=True)
T = z['t']; dmax = z['dmax']

# 为每个候选算波形特征（用峰值对齐的时刻）
rows = []
for t in T:
    p = peak_align(float(t))
    if p is None:
        continue
    tp = ft[p]
    w = wave_shape(tp, half=0.10)     # 已对齐到峰值，只看 ±100ms
    if w is None:
        continue
    rows.append((float(t), tp, w))
print('候选 %d 算出波形特征 %d' % (len(T), len(rows)))

TT = np.array([r[0] for r in rows])
TP = np.array([r[1] for r in rows])
DEC = np.array([r[2]['decay_ms'] for r in rows])
DUR = np.array([r[2]['dur_ms'] for r in rows])
SHP = np.array([r[2]['sharpness'] for r in rows])
ATK = np.array([r[2]['attack_ms'] for r in rows])
PKV = np.array([r[2]['peak'] for r in rows])

# 标签：本体 = 距可闻击球最近且在 ±0.3s 内、并且是那个窗口内最强候选
body = np.zeros(len(TT), bool)
for a in A:
    near = np.flatnonzero(np.abs(TT - a) <= 0.30)
    if len(near) == 0:
        continue
    body[near[np.argmax(dmax[near])]] = True
print('本体 %d 个' % body.sum())


def auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return .5
    v = np.r_[a, b]
    o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(1, len(v) + 1)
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
print('=== 单特征可分性（正=击球本体，负=其余候选）===')
for name, v in (('衰减时间decay', DEC), ('持续时间dur', DUR), ('峰前后比sharp', SHP),
                 ('起振时间attack', ATK), ('峰值电平peak', PKV)):
    print('  %-14s AUC=%.3f   击球中位 %8.2f   其他中位 %8.2f'
          % (name, auc(v[body], v[~body]), np.median(v[body]), np.median(v[~body])))

print()
print('=== 「衰减时间」单阈值的效果 ===')
print('  阈值ms   击球命中   命中/45   误纳候选')
for thr in (20, 30, 40, 50, 60, 80, 100):
    sel = DEC <= thr
    print('  %5d   %3d/45   %5.1f%%   %4d' % (thr, int((sel & body).sum()), 100 * (sel & body).sum() / 45, int((sel & ~body).sum())))

print()
print('=== 「持续时间」单阈值的效果 ===')
print('  阈值ms   击球命中   命中/45   误纳候选')
for thr in (30, 40, 50, 60, 80, 100, 150):
    sel = DUR <= thr
    print('  %5d   %3d/45   %5.1f%%   %4d' % (thr, int((sel & body).sum()), 100 * (sel & body).sum() / 45, int((sel & ~body).sum())))

print()
print('=== 联合（衰减 且 持续）===')
print('  decay<= dur<=   击球命中  命中/45  误纳')
for dt in (30, 40, 60, 80):
    for ut in (40, 60, 80, 120):
        sel = (DEC <= dt) & (DUR <= ut)
        print('  %5d  %5d   %3d/45  %5.1f%%  %4d'
              % (dt, ut, int((sel & body).sum()), 100 * (sel & body).sum() / 45, int((sel & ~body).sum())))

np.savez('sig/wavefeat.npz', t=TT, tp=TP, decay=DEC, dur=DUR, sharp=SHP, attack=ATK, peakv=PKV, body=body)
