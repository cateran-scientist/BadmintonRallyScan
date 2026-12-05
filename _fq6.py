# -*- coding: utf-8 -*-
"""频域规则·诚实评测（前半段学、后半段考）。

三类事件（严格按用户口径）：
  HIT  = 距人标可闻击球 <=0.30s
  LAND = 距人标球落 <=0.40s（球落地，不算击球，但也不算邻场噪声——单独看）
  NEG  = 距任何击球 >1.20s 且不是球落
         用户确认【邻场没有击球声】→ 这些全是真误报

特征（全部来自音频，无画面）：
  F1 各频带抬升（48kHz, 26 个 log 频带 150~16000Hz）
  F2 8~16kHz「咝声」抬升（击球的标志）
  F3 高频衰减时间（瞬态 vs 持续：击球是碰撞，高频来得快去得快）
  F4 宽带衰减时间 / 持续时间
  F5 谱质心 / 平坦度 / 响度

评测口径（用户定义的词）：
  检测率 = 检出的人标可闻击球数 / 45
  可信度 = 检出的机标事件中落在人标击球附近的比例
"""
import json
import wave
import numpy as np

CLEAN_END = 175.0
NFFT = 512
HOP = 64
TOL = 0.30
LAND_TOL = 0.40
SPLIT = 87.5

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in (d.get('hits_audible') or [])))
A = A[A < CLEAN_END]
L = np.array(sorted(float(x) for x in (d.get('landings') or [])))
L = L[L < CLEAN_END]
print('人标：可闻击球 %d 拍 / 球落 %d 个' % (len(A), len(L)))


def read_wav(p):
    w = wave.open(p, 'rb')
    n = w.getnframes(); ch = w.getnchannels(); sr = w.getframerate()
    x = np.frombuffer(w.readframes(n), dtype='<i2').astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    return x, sr


x48, SR = read_wav('sig/clean48_175s.wav')
nf = 1 + (len(x48) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = (np.abs(np.fft.rfft(x48[ii] * np.hanning(NFFT), axis=1)) ** 2).T
f = np.fft.rfftfreq(NFFT, 1 / SR)
ft = (np.arange(nf) * HOP + NFFT / 2) / SR
df = HOP / SR
print('时频图 %s，帧距 %.2f ms' % (SP.shape, df * 1000))


def rolling_median(v, win, chunk=4096):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    sv = sliding_window_view(pad, win)[:len(v)]
    out = np.empty(len(v), dtype=np.float32)
    for i in range(0, len(v), chunk):
        out[i:i + chunk] = np.median(sv[i:i + chunk], axis=1)
    return out


NB = 26
edges = np.exp(np.linspace(np.log(150), np.log(16000), NB + 1))
_k = [(i, np.flatnonzero((f >= edges[i]) & (f < edges[i + 1]))) for i in range(NB)]
_k = [(i, b) for i, b in _k if len(b)]
bidx = [b for _, b in _k]
ctr = np.array([np.sqrt(edges[i] * edges[i + 1]) for i, _ in _k])
BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)
BG = np.array([rolling_median(BP[b], int(4.0 / df)) for b in range(len(bidx))])
RISE = BP - BG
dmean = RISE.mean(0)
I_SIZ = np.flatnonzero(ctr >= 8000)          # 8~16k 咝声带
I_HF = np.flatnonzero((ctr >= 4000) & (ctr < 8000))
I_BODY = np.flatnonzero((ctr >= 330) & (ctr <= 1200))
print('咝声带 %s' % ' '.join(str(int(ctr[i])) for i in I_SIZ))
print('身段带 %s' % ' '.join(str(int(ctr[i])) for i in I_BODY))

# ---------- 候选 ----------
idx = np.flatnonzero(dmean > 2.0)
kept = []
for p in idx:
    if kept and (ft[p] - ft[kept[-1]]) < 0.05:
        if dmean[p] > dmean[kept[-1]]:
            kept[-1] = p
    else:
        kept.append(p)
cand = np.array(kept)


def band_env_decay(band_idx, pk, t_hi_ms=120.0):
    """某些频带在峰值后的衰减时间（从峰降到 -12dB），多带取最大。"""
    n = int(t_hi_ms / 1000.0 / df)
    if n < 3 or pk + n > nf:
        return 999.0
    seg = RISE[band_idx, pk:pk + n]
    if seg.ndim == 2:
        seg = seg.max(0)
    j = int(np.argmax(seg)); pv = float(seg[j])
    if pv <= 0:
        return 999.0
    k = j
    while k < len(seg) - 1 and seg[k] > pv - 12:
        k += 1
    return (k - j) * df * 1000.0


rows = []
for p in cand:
    a = max(0, p - int(0.20 / df)); b = min(nf, p + int(0.20 / df))
    if b - a < 15:
        continue
    pk = a + int(np.argmax(dmean[a:b]))
    a2 = max(0, pk - int(0.05 / df)); b2 = min(nf, pk + int(0.13 / df))
    br = RISE[:, a2:b2].max(1)
    pw = SP[:, pk] + 1e-12
    fm = f >= 150
    pf = pw[fm]; ff = f[fm]
    tot = float(pf.sum())
    # 咝声带的时间结构：抬升峰值、以及峰值后多快掉下去
    _sz = RISE[I_SIZ, a2:b2]
    _sz = _sz.max(0) if _sz.ndim == 2 else _sz
    siz_pk = a2 + int(np.argmax(_sz))
    rows.append(dict(
        t=float(ft[pk]),
        siz=float(br[I_SIZ].max()),
        sizsum=float(br[I_SIZ].mean()),
        hf=float(br[I_HF].mean()),
        body=float(br[I_BODY].mean()),
        brsum=float(br.mean()),
        dmean=float(dmean[pk]),
        sizdec=band_env_decay(I_SIZ, siz_pk),
        hfdec=band_env_decay(I_HF, siz_pk),
        brdec=band_env_decay(np.arange(len(bidx)), pk),
        centroid=float((ff * pf).sum() / tot),
        flat=float(np.exp(np.log(pf).mean()) / pf.mean()),
        loud=float(10 * np.log10(tot + 1e-12)),
        brvec=br,
    ))
F = rows
T = np.array([r['t'] for r in F])
distA = np.array([np.min(np.abs(A - t)) for t in T])
distL = np.array([np.min(np.abs(L - t)) if len(L) else 99 for t in T])
is_hit = distA <= TOL
is_land = (~is_hit) & (distL <= LAND_TOL)
is_neg = (~is_hit) & (~is_land) & (distA > 1.20)
print('事件 %d   HIT %d   LAND %d   NEG %d' % (len(F), is_hit.sum(), is_land.sum(), is_neg.sum()))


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


KEYS = ['siz', 'sizsum', 'hf', 'body', 'brsum', 'dmean', 'sizdec', 'hfdec', 'brdec',
        'centroid', 'flat', 'loud']
print()
print('=== 单特征 AUC（正=击球, 负=邻场噪声；另看对球落的排他性）===')
print('%-10s %10s %10s %10s %8s %8s' % ('特征', '击球中位', '负例中位', '球落中位', 'AUC负例', 'AUC球落'))
for k in KEYS:
    v = np.array([r[k] for r in F])
    print('%-10s %10.3f %10.3f %10.3f %8.3f %8.3f'
          % (k, np.median(v[is_hit]), np.median(v[is_neg]), np.median(v[is_land]),
             auc(v[is_hit], v[is_neg]), auc(v[is_hit], v[is_land])))

# ---------------- 规则：咝声 + 瞬态 ----------------
print()
print('=== 规则扫描：咝声抬升 >= S 且 高频衰减 <= D ===')
SIZ = np.array([r['siz'] for r in F])
SIZD = np.array([r['sizdec'] for r in F])
rowsout = []
for s_thr in (12, 16, 20, 24, 28, 32):
    for d_thr in (999, 120, 80, 60, 45, 35):
        sel = (SIZ >= s_thr) & (SIZD <= d_thr)
        if sel.sum() == 0:
            continue
        st_ = T[sel]
        # 抑制同一击球的重复（0.30s 内只留最响的一个）
        order = np.argsort(-np.array([F[i]['loud'] for i in np.flatnonzero(sel)]))
        picked = []
        for i in order:
            if any(abs(T[i] - T[j]) < 0.30 for j in picked):
                continue
            picked.append(i)
        pt = T[picked]
        det = sum(1 for a in A if np.min(np.abs(pt - a)) <= TOL)
        good = sum(1 for t in pt if np.min(np.abs(A - t)) <= TOL)
        rowsout.append((det / len(A), good / len(pt), s_thr, d_thr, len(pt), len(pt) - good))
rowsout.sort(key=lambda z: (-z[0], -z[1]))
print('  咝声>=  衰减<=  检出   检测率   可信度   误报')
for rec, prec, s, dd, n, fp in rowsout[:14]:
    print('  %6d  %6d  %4d  %6.1f%%  %6.1f%%  %4d' % (s, dd, n, 100 * rec, 100 * prec, fp))

# ---------------- 训练/测试分离 ----------------
print()
print('=== 训练集(前87.5s) / 测试集(后87.5s) 严格分离 ===')
tr = (T < SPLIT) & (is_hit | is_neg)
te = (T >= SPLIT) & (is_hit | is_neg)
print('训练 正%d 负%d   测试 正%d 负%d'
      % (int((tr & is_hit).sum()), int((tr & is_neg).sum()),
         int((te & is_hit).sum()), int((te & is_neg).sum())))


def fit_logreg(X, y, lam=1.0, iters=300):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    reg = np.r_[np.ones(X.shape[1]), 0.0]
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
        g = Xb.T @ (p - y) / len(X) + lam * reg * w / len(X)
        W = np.maximum(p * (1 - p), 1e-6)
        Hm = Xb.T @ (Xb * W[:, None]) / len(X) + lam * np.diag(reg) / len(X)
        try:
            step = np.linalg.solve(Hm + 1e-6 * np.eye(len(Hm)), g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-9:
            break
    return w


BRV = np.array([r['brvec'] for r in F])
for use in ('siz_only', 'bands', 'bands+time'):
    cols = []
    if use == 'siz_only':
        cols = [SIZ[:, None], SIZD[:, None]]
    elif use == 'bands':
        cols = [BRV]
    else:
        cols = [BRV, SIZD[:, None], np.array([r['brdec'] for r in F])[:, None],
                np.array([r['centroid'] for r in F])[:, None]]
    X = np.hstack(cols)
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
    Xs = (X - mu) / sd
    w = fit_logreg(Xs[tr], is_hit[tr].astype(float), lam=3.0)
    Xb = np.hstack([Xs, np.ones((len(Xs), 1))])
    sc = 1 / (1 + np.exp(-np.clip(Xb @ w, -30, 30)))
    m = te
    print('  [%s] 测试集 AUC=%.3f' % (use, auc(sc[m], is_hit[m].astype(float))))
    for th in (0.5, 0.8, 0.9, 0.95):
        sel = sc >= th
        if sel.sum() == 0:
            continue
        st_ = T[sel]
        picked = []
        order = np.argsort(-np.array([F[i]['loud'] for i in np.flatnonzero(sel)]))
        for i in order:
            if any(abs(T[i] - T[j]) < 0.30 for j in picked):
                continue
            picked.append(i)
        pt = T[picked]
        det = sum(1 for a in A if np.min(np.abs(pt - a)) <= TOL)
        good = sum(1 for t in pt if np.min(np.abs(A - t)) <= TOL)
        print('     阈值%.2f → 检出%3d 检测率%5.1f%% 可信度%5.1f%% 误报%3d'
              % (th, len(pt), 100 * det / len(A), 100 * good / max(1, len(pt)), len(pt) - good))

np.savez('sig/fq6.npz', t=T, is_hit=is_hit, is_land=is_land, is_neg=is_neg,
         siz=SIZ, sizdec=SIZD, distA=distA, distL=distL,
         BR=BRV, ctr=ctr,
         hf=np.array([r['hf'] for r in F]),
         body=np.array([r['body'] for r in F]),
         brsum=np.array([r['brsum'] for r in F]),
         brdec=np.array([r['brdec'] for r in F]),
         centroid=np.array([r['centroid'] for r in F]),
         loud=np.array([r['loud'] for r in F]))
print()
print('已存 sig/fq6.npz')
