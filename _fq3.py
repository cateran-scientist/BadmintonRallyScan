# -*- coding: utf-8 -*-
"""干净版频域判定实验（修正上一版的分组污染）。

上一版的错：「尖利非击球」里 90% 是击球的回声/第二峰（距击球 <0.35s），
不是独立干扰，所以 AUC 全被污染。

这一版按用户给的事实分组：
  HIT  = 距人标可闻击球 <= 0.30s 的候选（每个击球只取最强的一个）
  ECHO = 距击球 0.30~1.20s 的候选（同一击球的回声/余音，不做判别依据）
  NEG  = 距任何击球 > 1.20s 的候选 —— 用户确认【邻场没有击球声】，
         所以这些全是真负样本（球鞋声/人声/邻场动静），可以直接当负例。

要找的判据（频域、物理）：
  击球 = 球拍/球头撞击 → 低中频(400~1000Hz)有"身段"，且全频段同时起振
  球鞋 = 橡胶摩擦 → 能量堆在 3~12kHz，低中频很弱
  → 判别量 = 低中频抬升 - 高频抬升

另测：把采样率提到 48kHz 能多拿到 8~16kHz（现有流水线是 16kHz，8kHz 以上全丢）。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 512, 64        # 10.7ms 窗 / 1.33ms 步进（要看得清瞬态）
TOL = 0.30
ECHO_GAP = 1.20

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in (d.get('hits_audible') or [])))
A = A[A < CLEAN_END]
print('人标可闻击球 %d 拍（限前 %.0fs）' % (len(A), CLEAN_END))

x = np.load('sig/clean48_175s.npy').astype(np.float64)
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = (np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)) ** 2).T
f = np.fft.rfftfreq(NFFT, 1 / SR)
ft = (np.arange(nf) * HOP + NFFT / 2) / SR
df = HOP / SR
print('时频图 %s，帧距 %.2f ms，频率分辨率 %.1f Hz' % (SP.shape, df * 1000, f[1]))


def rolling_median(v, win, chunk=4096):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    sv = sliding_window_view(pad, win)[:len(v)]
    out = np.empty(len(v), dtype=np.float32)
    for i in range(0, len(v), chunk):
        out[i:i + chunk] = np.median(sv[i:i + chunk], axis=1)
    return out


# ---------- 频带 ----------
NB = 26
edges = np.exp(np.linspace(np.log(150), np.log(16000), NB + 1))
bidx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(NB)]
bidx = [b for b in bidx if len(b)]
BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)
BG = np.array([rolling_median(BP[b], 1000) for b in range(len(bidx))])   # 4s 本底
RISE = BP - BG
dmean = RISE.mean(0)
print('频带中心 Hz:', ' '.join(str(int(np.sqrt(edges[i] * edges[i + 1]))) for i in range(len(bidx))))


def band_of(lo, hi):
    m = [i for i in range(len(bidx))
         if np.sqrt(edges[i] * edges[i + 1]) >= lo and np.sqrt(edges[i + 1] * edges[i + 2 if i + 1 < len(bidx) else i + 1]) <= hi]
    return m


# 手工分组（用中心频率落点）
ctr = np.array([np.sqrt(edges[i] * edges[i + 1]) for i in range(len(bidx))])
I_BODY = np.flatnonzero((ctr >= 400) & (ctr <= 1000))       # 低中频「身段」
I_HF = np.flatnonzero(ctr >= 3500)                          # 高频（摩擦）
I_VHF = np.flatnonzero(ctr >= 8000)                         # 超高频（16k 采样拿不到）
I_MID = np.flatnonzero((ctr > 1000) & (ctr < 3500))
print('低中频带 %s' % ' '.join(str(int(ctr[i])) for i in I_BODY))
print('高频带   %s' % ' '.join(str(int(ctr[i])) for i in I_HF))


# ---------- 候选（检测率优先）----------
idx = np.flatnonzero(dmean > 2.0)
kept = []
for p in idx:
    if kept and (ft[p] - ft[kept[-1]]) < 0.05:
        if dmean[p] > dmean[kept[-1]]:
            kept[-1] = p
    else:
        kept.append(p)
cand = np.array(kept)
print('候选 %d' % len(cand))


def feat(t):
    p0 = int(np.argmin(np.abs(ft - t)))
    a = max(0, p0 - int(0.20 / df)); b = min(nf, p0 + int(0.20 / df))
    if b - a < 15:
        return None
    pk = a + int(np.argmax(dmean[a:b]))
    a2 = max(0, pk - int(0.05 / df)); b2 = min(nf, pk + int(0.13 / df))
    if b2 - a2 < 10:
        return None
    br = RISE[:, a2:b2].max(1)               # 每频带最大抬升 dB
    pw = SP[:, pk] + 1e-12
    fm = f >= 150
    pf = pw[fm]; ff = f[fm]
    tot = float(pf.sum())
    # 时间结构：包络
    env = dmean[a2:b2]
    j = int(np.argmax(env)); pv = env[j]
    k = j
    while k < len(env) - 1 and env[k] > pv - 12:
        k += 1
    decay = (k - j) * df * 1000.0
    lo = j
    while lo > 0 and env[lo] > pv - 12:
        lo -= 1
    return dict(
        t=float(ft[pk]),
        body=float(br[I_BODY].mean()),
        hf=float(br[I_HF].mean()),
        vhf=float(br[I_VHF].mean()) if len(I_VHF) else 0.0,
        mid=float(br[I_MID].mean()),
        ratio_body_hf=float(br[I_BODY].mean() - br[I_HF].mean()),
        ratio_body_vhf=float(br[I_BODY].mean() - br[I_VHF].mean()) if len(I_VHF) else 0.0,
        dmean=float(dmean[pk]),
        brsum=float(br.mean()), brmax=float(br.max()),
        centroid=float((ff * pf).sum() / tot),
        flat=float(np.exp(np.log(pf).mean()) / pf.mean()),
        pfhf=float(pf[ff >= 4000].sum() / tot),
        pflf=float(pf[ff < 1200].sum() / tot),
        decay=decay,
        dur=float((k - lo) * df * 1000.0),
        level=float(10 * np.log10(tot + 1e-12)),
        br=br,
    )


F = [f for f in (feat(float(ft[p])) for p in cand) if f is not None]
T = np.array([f['t'] for f in F])
distA = np.array([np.min(np.abs(A - t)) for t in T])
print('算出特征 %d' % len(F))

# ---------- 分组（干净版）----------
hit_idx = []
for a in A:
    near = np.flatnonzero(np.abs(T - a) <= TOL)
    if len(near):
        hit_idx.append(int(near[np.argmax([F[i]['level'] for i in near])]))
hit_idx = sorted(set(hit_idx))
is_hit = np.zeros(len(F), bool); is_hit[hit_idx] = True
is_echo = (~is_hit) & (distA <= ECHO_GAP)
is_neg = distA > ECHO_GAP
print('HIT %d   ECHO %d   NEG %d（邻场/球鞋/人声，全是可信负样本）'
      % (is_hit.sum(), is_echo.sum(), is_neg.sum()))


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


KEYS = ['body', 'hf', 'vhf', 'mid', 'ratio_body_hf', 'ratio_body_vhf', 'dmean', 'brsum', 'brmax',
        'centroid', 'flat', 'pfhf', 'pflf', 'decay', 'dur', 'level']
print()
print('=== 单特征（AUC 正=击球 vs 负=邻场/球鞋/��声）===')
print('%-16s %10s %10s %10s %8s %8s' % ('特征', '击球中位', '负例中位', '回声中位', 'AUC', 'AUC(击vs回声)'))
for k in KEYS:
    v = np.array([f[k] for f in F])
    print('%-16s %10.3f %10.3f %10.3f %8.3f %8.3f'
          % (k, np.median(v[is_hit]), np.median(v[is_neg]), np.median(v[is_echo]),
             auc(v[is_hit], v[is_neg]), auc(v[is_hit], v[is_echo])))

print()
print('=== 各频带抬升（dB，中位数）：击球 vs 负例 ===')
BR = np.array([f['br'] for f in F])
print('%-9s %9s %9s %9s %8s' % ('频带Hz', '击球', '负例', '回声', 'AUC'))
for i in range(len(bidx)):
    print('%-9d %9.2f %9.2f %9.2f %8.3f'
          % (int(ctr[i]), np.median(BR[is_hit, i]), np.median(BR[is_neg, i]),
             np.median(BR[is_echo, i]), auc(BR[is_hit, i], BR[is_neg, i])))

print()
print('=== 负例里「最像击球」的 15 个（看漏检风险）===')
key = 'ratio_body_hf'
v = np.array([f[key] for f in F])
for i in np.flatnonzero(is_neg)[np.argsort(-v[np.flatnonzero(is_neg)])][:15]:
    f = F[i]
    print('  t=%7.2f  ratio %+6.2f  body %5.1f  hf %5.1f  level %5.1f  衰减 %5.1fms  质心 %6.0f'
          % (f['t'], f[key], f['body'], f['hf'], f['level'], f['decay'], f['centroid']))

print()
print('=== 击球里「最像球鞋」的 15 个（看检测率会掉多少）===')
for i in np.flatnonzero(is_hit)[np.argsort(v[np.flatnonzero(is_hit)])][:15]:
    f = F[i]
    print('  t=%7.2f  ratio %+6.2f  body %5.1f  hf %5.1f  level %5.1f  衰减 %5.1fms  质心 %6.0f'
          % (f['t'], f[key], f['body'], f['hf'], f['level'], f['decay'], f['centroid']))

np.savez('sig/fq3.npz', t=T, distA=distA, is_hit=is_hit, is_echo=is_echo, is_neg=is_neg,
         body=np.array([f['body'] for f in F]), hf=np.array([f['hf'] for f in F]),
         vhf=np.array([f['vhf'] for f in F]), mid=np.array([f['mid'] for f in F]),
         ratio_body_hf=np.array([f['ratio_body_hf'] for f in F]),
         ratio_body_vhf=np.array([f['ratio_body_vhf'] for f in F]),
         dmean=np.array([f['dmean'] for f in F]),
         brsum=np.array([f['brsum'] for f in F]), brmax=np.array([f['brmax'] for f in F]),
         centroid=np.array([f['centroid'] for f in F]), flat=np.array([f['flat'] for f in F]),
         pfhf=np.array([f['pfhf'] for f in F]), pflf=np.array([f['pflf'] for f in F]),
         decay=np.array([f['decay'] for f in F]), dur=np.array([f['dur'] for f in F]),
         level=np.array([f['level'] for f in F]), BR=BR, ctr=ctr)
print('已存 sig/fq3.npz')
