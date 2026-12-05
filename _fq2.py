# -*- coding: utf-8 -*-
"""决定性实验：击球 vs 球鞋（尖利的高频摩擦声）——纯频域。

分三组：
  HIT        = 人标可闻击球（45 拍）
  SHARP_NON  = 「尖利」的尖利非击球事件（高频占比高、但不在任何击球时刻）
               —— 这是球鞋声那一类，最难分的一组
  DULL_FAR   = 邻场的声音（用户确认邻场没有击球声，所以全是负样本）

用同一个特征集分别比：
  HIT vs SHARP_NON   ← 这一对决定「能不能只靠频域认出球鞋」
  HIT vs DULL_FAR    ← 这一对决定「能不能挡住邻场」
"""
import json
import numpy as np
import cv2

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 1024, 128
TOL = 0.30

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in (d.get('hits_audible') or [])))
A = A[A < CLEAN_END]
print('人标可闻击球 %d 拍' % len(A))

x = np.load('sig/clean48_175s.npy').astype(np.float64)
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = (np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)) ** 2).T
f = np.fft.rfftfreq(NFFT, 1 / SR)
ft = (np.arange(nf) * HOP + NFFT / 2) / SR
df = HOP / SR


def rolling_median(v, win, chunk=4096):
    from numpy.lib.stride_tricks import sliding_window_view
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    sv = sliding_window_view(pad, win)[:len(v)]
    out = np.empty(len(v), dtype=np.float32)
    for i in range(0, len(v), chunk):
        out[i:i + chunk] = np.median(sv[i:i + chunk], axis=1)
    return out


# 频带
NB = 24
edges = np.exp(np.linspace(np.log(150), np.log(16000), NB + 1))
bidx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(NB)]
bidx = [b for b in bidx if len(b)]
BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)
BG = np.array([rolling_median(BP[b], 1000) for b in range(len(bidx))])
RISE = BP - BG
dmean = RISE.mean(0)

# ---- 候选：宽带抬升的局部极大（宽松，检测率优先）----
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
    """给一个时刻算频域特征（先在 ±0.2s 内对齐到能量峰）。"""
    p0 = int(np.argmin(np.abs(ft - t)))
    a = max(0, p0 - int(0.20 / df)); b = min(nf, p0 + int(0.20 / df))
    if b - a < 10:
        return None
    pk = a + int(np.argmax(dmean[a:b]))
    pw = SP[:, pk] + 1e-12
    fm = f >= 150
    pf = pw[fm]; ff = f[fm]
    tot = float(pf.sum())
    # 各频带抬升（峰值前 40ms ~ 后 120ms 的最大抬升）
    a2 = max(0, pk - int(0.04 / df)); b2 = min(nf, pk + int(0.12 / df))
    br = RISE[:, a2:b2].max(1)
    # 频带能量的时间结构：各频带峰值时刻
    tpk = []
    for i in range(len(bidx)):
        seg = RISE[i, a2:b2]
        j = int(np.argmax(seg))
        tpk.append(j * df)
    tpk = np.array(tpk)
    # 谱形（峰值帧）
    prof = np.array([10 * np.log10(pf[(ff >= edges[i]) & (ff < edges[i + 1])].sum() + 1e-12)
                     for i in range(len(bidx))])
    prof = prof - prof.max()
    return dict(t=float(ft[pk]), pk=int(pk),
                centroid=float((ff * pf).sum() / tot),
                flat=float(np.exp(np.log(pf).mean()) / pf.mean()),
                hf=float(pf[ff >= 4000].sum() / tot),
                lf=float(pf[ff < 1200].sum() / tot),
                mid=float(pf[(ff >= 1200) & (ff < 4000)].sum() / tot),
                hf2=float(pf[ff >= 8000].sum() / tot),
                br=br, prof=prof, tpk=tpk,
                spread=float((tpk.max() - tpk.min()) * 1000),
                br_sum=float(br.mean()), br_max=float(br.max()),
                level=float(10 * np.log10(tot + 1e-12)),
                slope=float(np.polyfit(np.log2(ff), 10 * np.log10(pf + 1e-12), 1)[0]))


F = [feat(float(ft[p])) for p in cand]
F = [f for f in F if f is not None]
T = np.array([f['t'] for f in F])
distA = np.array([np.min(np.abs(A - t)) for t in T])
print('算出特征 %d' % len(F))

# ---- 分组 ----
# HIT：每个击球取「最近且最强」的候选作为本体
hit_idx = []
for a in A:
    near = np.flatnonzero(np.abs(T - a) <= TOL)
    if len(near):
        hit_idx.append(int(near[np.argmax([F[i]['level'] for i in near])]))
hit_idx = sorted(set(hit_idx))
is_hit = np.zeros(len(F), bool); is_hit[hit_idx] = True

hf_all = np.array([f['hf'] for f in F])
thr_hf = np.percentile(hf_all[~is_hit], 90)
non_hit = ~is_hit
is_sharp = non_hit & (hf_all >= thr_hf)          # 尖利但不是击球
is_dull = non_hit & (hf_all < thr_hf)            # 闷的（多半是邻场/人声）
print('HIT %d  SHARP_NON %d (hf>=%.3f)  DULL %d'
      % (is_hit.sum(), is_sharp.sum(), thr_hf, is_dull.sum()))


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


KEYS = ['centroid', 'flat', 'hf', 'hf2', 'lf', 'mid', 'slope', 'spread', 'br_sum', 'br_max', 'level']
print()
print('=== 单特征：AUC(击球 vs 尖利非击球)  /  AUC(击球 vs 闷的非击球) ===')
print('%-12s %10s %10s %10s %10s %8s %8s' % ('特征', '击球中位', '尖利中位', '闷中位', 'AUC尖利', 'AUC闷', ''))
for k in KEYS:
    v = np.array([f[k] for f in F])
    print('%-12s %10.3f %10.3f %10.3f %10.3f %8.3f'
          % (k, np.median(v[is_hit]), np.median(v[is_sharp]), np.median(v[is_dull]),
             auc(v[is_hit], v[is_sharp]), auc(v[is_hit], v[is_dull])))

print()
print('=== 24 段 log 频带抬升（dB，中位数）===')
BR = np.array([f['br'] for f in F])
print('%-9s %9s %9s %9s %8s %8s' % ('频带Hz', '击球', '尖利非击球', '闷的非击球', 'AUC尖', 'AUC闷'))
for i in range(len(bidx)):
    print('%-9d %9.2f %9.2f %9.2f %8.3f %8.3f'
          % (int(np.sqrt(edges[i] * edges[i + 1])),
             np.median(BR[is_hit, i]), np.median(BR[is_sharp, i]), np.median(BR[is_dull, i]),
             auc(BR[is_hit, i], BR[is_sharp, i]), auc(BR[is_hit, i], BR[is_dull, i])))

print()
print('=== 尖利非击球事件样例（前 20 个，按 level）===')
for i in np.flatnonzero(is_sharp)[np.argsort(-np.array([F[j]['level'] for j in np.flatnonzero(is_sharp)]))][:20]:
    f = F[i]
    print('  t=%7.2f  距最近击球 %5.2fs  level %5.1f  质心 %6.0fHz  hf %.3f  lf %.3f  频带时刻差 %5.1fms'
          % (f['t'], distA[i], f['level'], f['centroid'], f['hf'], f['lf'], f['spread']))

# ---------- 画频谱图 ----------
def spec_img(times, title, path, n=6):
    W, H = 1500, 420
    img = np.full((H, W, 3), 18, np.uint8)
    picks = [t for t in times if 0.2 < t < 170][:n]
    if not picks:
        return
    panels = len(picks)
    ph = H // panels
    for pi, t in enumerate(picks):
        p0 = int(np.argmin(np.abs(ft - t)))
        a = max(0, p0 - int(0.06 / df)); b = min(nf, p0 + int(0.16 / df))
        seg = 10 * np.log10(SP[:, a:b] + 1e-12)
        vmax = seg.max()
        seg = np.clip(seg - vmax + 60, 0, 60)
        im = cv2.applyColorMap(seg.astype(np.uint8), cv2.COLORMAP_INFERNO)
        im = cv2.resize(im, (W - 60, ph - 24), interpolation=cv2.INTER_AREA)
        y0 = pi * ph + 24
        img[y0:y0 + im.shape[0], 30:30 + im.shape[1]] = im
        cv2.putText(img, 't=%.2f  level=%.0f  hf=%.3f' % (t, F[0]['level'], 0), (32, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)
    # 频率刻度
    for hz in (500, 1000, 2000, 4000, 8000, 12000):
        xx = 30 + int((np.log(hz) - np.log(150)) / (np.log(16000) - np.log(150)) * (W - 60))
        for pi in range(panels):
            cv2.line(img, (xx, pi * ph + 24), (xx, pi * ph + 24 + ph - 24), (80, 80, 80), 1)
        cv2.putText(img, '%d' % hz, (xx - 14, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.putText(img, title, (30, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(path, img)
    print('  画好 %s' % path)


hit_t = [F[i]['t'] for i in hit_idx]
sharp_t = [F[i]['t'] for i in np.flatnonzero(is_sharp)][:40]
spec_img(hit_t, 'HIT - human-labeled hits', 'sig/fq_hit.png')
spec_img(sharp_t, 'SHARP NON-HIT (shoe-like)', 'sig/fq_sharp.png')

np.savez('sig/fq2.npz', t=T, distA=distA, is_hit=is_hit, is_sharp=is_sharp, is_dull=is_dull,
         hf=hf_all, level=np.array([f['level'] for f in F]),
         centroid=np.array([f['centroid'] for f in F]),
         flat=np.array([f['flat'] for f in F]),
         lf=np.array([f['lf'] for f in F]),
         mid=np.array([f['mid'] for f in F]),
         hf2=np.array([f['hf2'] for f in F]),
         spread=np.array([f['spread'] for f in F]),
         br_sum=np.array([f['br_sum'] for f in F]),
         br_max=np.array([f['br_max'] for f in F]),
         slope=np.array([f['slope'] for f in F]),
         BR=BR, hit_idx=np.array(hit_idx))
print('已存 sig/fq2.npz')
