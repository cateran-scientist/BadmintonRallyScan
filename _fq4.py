# -*- coding: utf-8 -*-
"""频域判别力·干净版（对齐最终评测口径）。

分组口径 = 最终评测口径：
  POS = 所有距人标可闻击球 <=0.30s 的事件（含回声，评测时也算命中）
  NEG = 所有距任何击球 >1.20s 的事件
        —— 用户确认【邻场没有击球声】，所以这些 100% 是误报，可以放心当负例
  MID = 0.30~1.20s 之间的（同一击球的回声/余音）

要回答的三个问题：
  Q1 频域到底能不能分开？（单特征 AUC，用「响的负例」这个最难的口径）
  Q2 判别信息在 8kHz 以上吗？（16kHz 采样拿不到，决定要不要改采样率）
  Q3 用户确认的球鞋声（0~0.75s）长什么样？
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 512, 64
TOL = 0.30
NEG_GAP = 1.20

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in (d.get('hits_audible') or [])))
A = A[A < CLEAN_END]
H = np.array(sorted(float(x) for x in (d.get('hits') or [])))
H = H[H < CLEAN_END]
print('人标：可闻击球 %d / 所有击球 %d' % (len(A), len(H)))

x48 = np.load('sig/clean48_175s.npy').astype(np.float64)
x16 = np.load('sig/clean16_175s.npy').astype(np.float64) if __import__('os').path.exists('sig/clean16_175s.npy') else None
print('48k 音频 %d 样本 (%.1fs)' % (len(x48), len(x48) / SR))


def build(x, sr):
    nf = 1 + (len(x) - NFFT) // HOP
    ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
    SP = (np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)) ** 2).T
    f = np.fft.rfftfreq(NFFT, 1 / sr)
    ft = (np.arange(nf) * HOP + NFFT / 2) / sr
    return SP, f, ft


def rolling_median(v, win, chunk=4096):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    sv = sliding_window_view(pad, win)[:len(v)]
    out = np.empty(len(v), dtype=np.float32)
    for i in range(0, len(v), chunk):
        out[i:i + chunk] = np.median(sv[i:i + chunk], axis=1)
    return out


def analyze(x, sr, label):
    SP, f, ft = build(x, sr)
    df = HOP / sr
    NB = 26
    edges = np.exp(np.linspace(np.log(150), np.log(min(16000, sr / 2 - 1)), NB + 1))
    bidx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(NB)]
    bidx = [b for b in bidx if len(b)]
    BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)
    BG = np.array([rolling_median(BP[b], int(4.0 / df)) for b in range(len(bidx))])
    RISE = BP - BG
    dmean = RISE.mean(0)
    ctr = np.array([np.sqrt(edges[i] * edges[i + 1]) for i in range(len(bidx))])

    # 候选
    idx = np.flatnonzero(dmean > 2.0)
    kept = []
    for p in idx:
        if kept and (ft[p] - ft[kept[-1]]) < 0.05:
            if dmean[p] > dmean[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    cand = np.array(kept)

    rows = []
    for p in cand:
        a = max(0, p - int(0.20 / df)); b = min(len(ft), p + int(0.20 / df))
        if b - a < 15:
            continue
        pk = a + int(np.argmax(dmean[a:b]))
        a2 = max(0, pk - int(0.05 / df)); b2 = min(len(ft), pk + int(0.13 / df))
        if b2 - a2 < 10:
            continue
        br = RISE[:, a2:b2].max(1)
        pw = SP[:, pk] + 1e-12
        fm = f >= 150
        pf = pw[fm]; ff = f[fm]
        tot = float(pf.sum())
        env = dmean[a2:b2]
        j = int(np.argmax(env)); pv = env[j]
        k = j
        while k < len(env) - 1 and env[k] > pv - 12:
            k += 1
        rows.append(dict(
            t=float(ft[pk]),
            dmean=float(dmean[pk]),
            brsum=float(br.mean()), brmax=float(br.max()),
            centroid=float((ff * pf).sum() / tot),
            flat=float(np.exp(np.log(pf).mean()) / pf.mean()),
            pfhf=float(pf[ff >= 4000].sum() / tot),
            pflf=float(pf[ff < 1200].sum() / tot),
            decay=float((k - j) * df * 1000.0),
            loud=float(10 * np.log10(tot + 1e-12)),
            brvec=br, ctr=ctr))
    F = rows
    T = np.array([f['t'] for f in F])
    distA = np.array([np.min(np.abs(A - t)) for t in T])
    pos = distA <= TOL
    neg = distA > NEG_GAP
    return F, T, pos, neg, ctr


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


# ================= 48 kHz =================
F, T, POS, NEG, CTR = analyze(x48, SR, '48k')
print()
print('48kHz：事件 %d   POS(距击球<=0.3s) %d   NEG(>1.2s) %d' % (len(F), POS.sum(), NEG.sum()))
LOUD = np.array([f['loud'] for f in F])
q = np.percentile(LOUD[POS], 25)
hard = NEG & (LOUD > q)
print('最难的负例子集（响度超过击球25分位的负例）: %d 个' % hard.sum())

KEYS = ['dmean', 'brsum', 'brmax', 'centroid', 'flat', 'pfhf', 'pflf', 'decay', 'loud']
print()
print('%-10s %10s %10s %10s %8s %10s' % ('特征', '击球中位', '负例中位', '硬负例中位', 'AUC全部', 'AUC硬负例'))
for k in KEYS:
    v = np.array([f[k] for f in F])
    print('%-10s %10.3f %10.3f %10.3f %8.3f %10.3f'
          % (k, np.median(v[POS]), np.median(v[NEG]), np.median(v[hard]),
             auc(v[POS], v[NEG]), auc(v[POS], v[hard])))

print()
print('=== 频带抬升（dB 中位数）：击球 vs 负例 vs 硬负例 ===')
BR = np.array([f['brvec'] for f in F])
print('%-9s %9s %9s %9s %8s %10s' % ('频带Hz', '击球', '负例', '硬负例', 'AUC全部', 'AUC硬负例'))
for i in range(len(CTR)):
    print('%-9d %9.2f %9.2f %9.2f %8.3f %10.3f'
          % (int(CTR[i]), np.median(BR[POS, i]), np.median(BR[NEG, i]), np.median(BR[hard, i]),
             auc(BR[POS, i], BR[NEG, i]), auc(BR[POS, i], BR[hard, i])))

# ---- Q3: 用户确认的球鞋声 ----
print()
print('=== Q3：用户确认的球鞋声（0~0.75s）逐 50ms 的频带抬升 ===')
df = HOP / SR
SP, f, ft = build(x48, SR)
NB = 26
edges = np.exp(np.linspace(np.log(150), np.log(16000), NB + 1))
bidx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(NB)]
bidx = [b for b in bidx if len(b)]
BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)
BG = np.array([rolling_median(BP[b], int(4.0 / df)) for b in range(len(bidx))])
RISE = BP - BG
ctr = np.array([np.sqrt(edges[i] * edges[i + 1]) for i in range(len(bidx))])
print('%-9s' % '频带Hz', ' '.join('%5d' % int(c) for c in ctr))
for t in np.arange(0.0, 0.80, 0.05):
    i = int(round(t / df))
    if i >= len(ft):
        break
    print('%5.2fs ' % t, ' '.join('%5.1f' % v for v in RISE[:, i]))

# ================= 16 kHz 对照 =================
if x16 is not None:
    F16, T16, POS16, NEG16, CTR16 = analyze(x16, 16000, '16k')
    print()
    print('=== Q2：16kHz 采样（流水线现在的做法）同样的特征 ===')
    print('事件 %d  POS %d  NEG %d' % (len(F16), POS16.sum(), NEG16.sum()))
    L16 = np.array([f['loud'] for f in F16])
    hard16 = NEG16 & (L16 > np.percentile(L16[POS16], 25))
    for k in KEYS:
        v = np.array([f[k] for f in F16])
        print('%-10s AUC全部 %8.3f   AUC硬负例 %8.3f   (48k 对应 %8.3f / %8.3f)'
              % (k, auc(v[POS16], v[NEG16]), auc(v[POS16], v[hard16]),
                 auc(np.array([f[k] for f in F])[POS], np.array([f[k] for f in F])[NEG]),
                 auc(np.array([f[k] for f in F])[POS], np.array([f[k] for f in F])[hard])))
    print()
    print('16k 频带抬升（击球 vs 硬负例）:')
    BR16 = np.array([f['brvec'] for f in F16])
    for i in range(len(CTR16)):
        print('  %6d Hz  击球 %6.2f  硬负例 %6.2f  AUC %6.3f'
              % (int(CTR16[i]), np.median(BR16[POS16, i]), np.median(BR16[hard16, i]),
                 auc(BR16[POS16, i], BR16[hard16, i])))

np.savez('sig/fq4.npz', t=T, pos=POS, neg=NEG, hard=hard, loud=LOUD,
         BR=BR, ctr=CTR,
         dmean=np.array([f['dmean'] for f in F]),
         brsum=np.array([f['brsum'] for f in F]),
         brmax=np.array([f['brmax'] for f in F]),
         centroid=np.array([f['centroid'] for f in F]),
         flat=np.array([f['flat'] for f in F]),
         pfhf=np.array([f['pfhf'] for f in F]),
         pflf=np.array([f['pflf'] for f in F]),
         decay=np.array([f['decay'] for f in F]))
print()
print('已存 sig/fq4.npz')
