# -*- coding: utf-8 -*-
"""纯音频·频域特征大表：把击球 / 球鞋 / 邻场噪声在频率上分开。

用户给的两条硬事实：
  (1) 球鞋声是「短促尖利的高频摩擦声」→ 频域上应表现为：高频突出、且高频段
      单独抬升（低频段没跟着跳）；
  (2) 邻场没有击球声 → 所有「远处强事件」都是真负样本，可以放心当负例用。

本脚本做的事：
  1) 自己做候选检测（不依赖流水线），保证检测率上限；
  2) 给每个候选算一整套频域特征；
  3) 逐特征报：击球中位数 / 噪声中位数 / 排序能力（AUC，越接近 1 越能分）；
  4) 报「频带峰值时刻差」——冲击（所有频带同一瞬间到峰）
     与摩擦（高频先到、低频后到）的区别，这是频域版的物理判据。
"""
import json
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 1024, 128          # 21.3ms 窗 / 2.67ms 步进
TOL = 0.30                     # 标注匹配容差（秒）

# ============ 读标注 ============
st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in (d.get('hits_audible') or [])))
H = np.array(sorted(float(x) for x in (d.get('hits') or [])))
L = np.array(sorted(float(x) for x in (d.get('landings') or [])))
A = A[A < CLEAN_END]; H = H[H < CLEAN_END]; L = L[L < CLEAN_END]
print('人标：可闻击球 %d / 所有击球 %d / 球落 %d （限前 %.0fs）' % (len(A), len(H), len(L), CLEAN_END))
light = np.array([h for h in H if np.min(np.abs(A - h)) > 0.5])
print('其中太轻听不见的 %d 个: %s' % (len(light), np.round(light, 2).tolist()))

# ============ 音频 ============
x = np.load('sig/clean48_175s.npy').astype(np.float64)
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = (np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)) ** 2).T   # (nfreq, nfr) 功率
f = np.fft.rfftfreq(NFFT, 1 / SR)
ft = (np.arange(nf) * HOP + NFFT / 2) / SR
df = HOP / SR
print('时频图 %s  帧距 %.2f ms  频率分辨率 %.1f Hz' % (SP.shape, df * 1000, f[1]))


def rolling_median(v, win, chunk=4096):
    pad = np.r_[np.full(win // 2, v[0]), v, np.full(win // 2, v[-1])]
    sv = sliding_window_view(pad, win)[:len(v)]
    out = np.empty(len(v), dtype=np.float32)
    for i in range(0, len(v), chunk):
        out[i:i + chunk] = np.median(sv[i:i + chunk], axis=1)
    return out


# ============ 频带 ============
NB = 20
edges = np.exp(np.linspace(np.log(150), np.log(12000), NB + 1))
bidx = [np.flatnonzero((f >= edges[i]) & (f < edges[i + 1])) for i in range(NB)]
bidx = [b for b in bidx if len(b)]
BP = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in bidx]).astype(np.float32)  # (NB,nfr)
print('log 频带 %d 个，中心 Hz: %s' % (len(bidx), ' '.join(str(int(np.sqrt(edges[i] * edges[i + 1]))) for i in range(len(bidx)))))

BG = np.array([rolling_median(BP[b], 1000) for b in range(len(bidx))])   # 4s 本底
RISE = BP - BG                        # 各频带抬升 dB
dmean = RISE.mean(0)                  # 宽带抬升（平均）
dmax = RISE.max(0)
dmin = RISE.min(0)                    # 最弱频带抬升（真宽带指标）
nband = (RISE > 6).sum(0)              # 同时跳变 >6dB 的频带数

# 4 个粗频带（冲击 vs 摩擦 的关键）
CB = [(200, 800), (800, 2000), (2000, 5000), (5000, 12000)]
cb_idx = [np.flatnonzero((f >= lo) & (f < hi)) for lo, hi in CB]
CB_RISE = np.array([10 * np.log10(SP[b].sum(0) + 1e-12) for b in cb_idx]).astype(np.float32)
CB_BG = np.array([rolling_median(CB_RISE[b], 1000) for b in range(4)])
CB_RISE = CB_RISE - CB_BG
CB_NAMES = ['200-800', '800-2k', '2k-5k', '5k-12k']

# ============ 候选检测（检测率优先，宁多勿漏）============
cand = []
for thr in (1.0,):
    idx = np.flatnonzero(dmean > thr)
    kept = []
    for p in idx:
        if kept and (ft[p] - ft[kept[-1]]) < 0.05:
            if dmean[p] > dmean[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    cand += kept
cand = np.array(sorted(set(cand)))
# 补：低频带单独抬升的候选（万一击球的低频成分很强但宽带被邻场压住）
for b in range(3):
    idx = np.flatnonzero(CB_RISE[b] > 6)
    kept = []
    for p in idx:
        if kept and (ft[p] - ft[kept[-1]]) < 0.05:
            if CB_RISE[b][p] > CB_RISE[b][kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    cand = np.array(sorted(set(cand.tolist() + kept)))
print('候选（宽带抬升>1dB 或 低频带>6dB）: %d 个' % len(cand))

# ============ 峰值对齐 + 特征 ============
rows = []
for p in cand:
    a = max(0, p - int(0.12 / df))
    b = min(nf, p + int(0.15 / df))
    if b - a < 8:
        continue
    # 峰值帧：用宽带抬升最大
    pk = a + int(np.argmax(dmean[a:b]))
    # 峰值前后各取一点做本底差（用频带抬升的峰值）
    pre0 = max(0, pk - int(0.10 / df)); pre1 = max(pre0 + 1, pk - int(0.02 / df))
    # --- 频域形状（峰值帧）---
    pw = SP[:, pk] + 1e-12
    fm = f >= 150
    pf = pw[fm]; ff = f[fm]
    tot = float(pf.sum())
    centroid = float((ff * pf).sum() / tot)
    flat = float(np.exp(np.log(pf).mean()) / pf.mean())
    slope = np.polyfit(np.log2(ff), 10 * np.log10(pf + 1e-12), 1)[0]
    hf = float(pf[ff >= 4000].sum() / tot)
    lf = float(pf[ff < 1200].sum() / tot)
    mid = float(pf[(ff >= 1200) & (ff < 4000)].sum() / tot)
    # --- 频带抬升（峰值前后最大抬升）---
    band_rise = RISE[:, a:b].max(1)
    # --- 4 粗频带抬升 ---
    cb_rise = CB_RISE[:, a:b].max(1)
    # --- 各粗频带的峰值时刻（冲击应同时）---
    tpk = []
    for k in range(4):
        seg = CB_RISE[k, a:b]
        j = int(np.argmax(seg))
        tpk.append((j * df))
    tpk = np.array(tpk)
    spread = float(tpk.max() - tpk.min())
    # 低频到高频的先后
    lead = float(tpk[0] - tpk[3])       # >0：低频晚到（摩擦）；<0：高频晚到
    # --- 各粗频带的上升时间（10%->90%）---
    def rise_ms(k):
        seg = CB_RISE[k, a:b]
        j = int(np.argmax(seg))
        pk = seg[j]
        if pk <= 0:
            return 999.0
        lo = j
        while lo > 0 and seg[lo] > 0.1 * pk:
            lo -= 1
        hi = j
        while hi < len(seg) - 1 and seg[hi] > 0.1 * pk:
            hi += 1
        return (hi - lo) * df * 1000.0
    r_lf = rise_ms(0); r_mid = rise_ms(1); r_hf = rise_ms(3)
    # --- 衰减（宽带）---
    env = dmean[a:b]
    j = int(np.argmax(env))
    k = j
    while k < len(env) - 1 and env[k] > env[j] - 12:
        k += 1
    decay = (k - j) * df * 1000.0
    rows.append(dict(
        t=float(ft[pk]), dmean=float(dmean[pk]), dmax=float(dmax[pk]),
        dmin=float(dmin[pk]), nband=int(nband[pk]),
        centroid=centroid, flat=flat, slope=float(slope),
        hf=hf, lf=lf, mid=mid,
        br=band_rise.copy(), cb=cb_rise.copy(),
        spread=spread, lead=lead, r_lf=r_lf, r_mid=r_mid, r_hf=r_hf,
        decay=decay, level=float(10 * np.log10(tot / 1000 + 1e-12)),
    ))
print('算出特征 %d 个' % len(rows))
T = np.array([r['t'] for r in rows])

# ============ 分类 ============
distA = np.array([np.min(np.abs(A - t)) for t in T])
distL = np.array([np.min(np.abs(L - t)) if len(L) else 99 for t in T])
is_hit = distA <= TOL
is_echo = (distA > TOL) & (distA <= 1.2)      # 击球后 1.2s 内（回声/余音）
is_far = distA > 1.2                            # 邻场/球鞋/人声
print('候选里：击球本体 %d  回声区 %d  远处噪声 %d' % (is_hit.sum(), is_echo.sum(), is_far.sum()))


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


print()
print('=== 单特征排序能力（正=击球本体，负=远处噪声）===')
print('%-22s %8s %8s %8s %8s   %s' % ('特征', '击球中位', '噪声中位', 'AUC', 'AUC(击vs回声)', '方向'))
feat_names = ['dmean', 'dmax', 'dmin', 'nband', 'centroid', 'flat', 'slope', 'hf', 'lf', 'mid',
              'spread', 'lead', 'r_lf', 'r_mid', 'r_hf', 'decay', 'level']
for nm in feat_names:
    v = np.array([r[nm] for r in rows])
    a1 = auc(v[is_hit], v[is_far])
    a2 = auc(v[is_hit], v[is_echo])
    print('%-22s %8.3f %8.3f %8.3f %8.3f' % (nm, np.median(v[is_hit]), np.median(v[is_far]), a1, a2))

print()
print('=== 4 个粗频带的抬升（dB，中位数）===')
print('%-8s %10s %10s %10s %10s' % ('频带', '击球', '回声', '远处噪声', 'AUC(击vs噪声)'))
for k in range(4):
    v = np.array([r['cb'][k] for r in rows])
    print('%-8s %10.2f %10.2f %10.2f %10.3f' % (CB_NAMES[k], np.median(v[is_hit]),
          np.median(v[is_echo]), np.median(v[is_far]), auc(v[is_hit], v[is_far])))

print()
print('=== 20 个 log 频带抬升（dB，中位数）===')
print('%-8s %10s %10s %10s %8s' % ('频带Hz', '击球', '回声', '远处噪声', 'AUC'))
BR = np.array([r['br'] for r in rows])
for i in range(len(bidx)):
    print('%-8d %10.2f %10.2f %10.2f %8.3f' % (int(np.sqrt(edges[i] * edges[i + 1])),
          np.median(BR[is_hit, i]), np.median(BR[is_echo, i]), np.median(BR[is_far, i]),
          auc(BR[is_hit, i], BR[is_far, i])))

print()
print('=== 邻场/远处强事件长什么样（level 最大的 12 个）===')
lv = np.array([r['level'] for r in rows])
for i in np.argsort(-lv)[:12]:
    r = rows[i]
    print('  t=%7.2f  level %5.1f  峰值时刻差 %5.1fms  低频晚到 %+6.1fms  '
          'cb=[%5.1f %5.1f %5.1f %5.1f]  衰减 %5.1fms'
          % (r['t'], r['level'], r['spread'] * 1000, r['lead'] * 1000,
             r['cb'][0], r['cb'][1], r['cb'][2], r['cb'][3], r['decay']))

np.savez('sig/fq1.npz', t=T, dmean=np.array([r['dmean'] for r in rows]),
         dmax=np.array([r['dmax'] for r in rows]),
         dmin=np.array([r['dmin'] for r in rows]),
         nband=np.array([r['nband'] for r in rows]),
         centroid=np.array([r['centroid'] for r in rows]),
         flat=np.array([r['flat'] for r in rows]),
         slope=np.array([r['slope'] for r in rows]),
         hf=np.array([r['hf'] for r in rows]),
         lf=np.array([r['lf'] for r in rows]),
         mid=np.array([r['mid'] for r in rows]),
         spread=np.array([r['spread'] for r in rows]),
         lead=np.array([r['lead'] for r in rows]),
         r_lf=np.array([r['r_lf'] for r in rows]),
         r_mid=np.array([r['r_mid'] for r in rows]),
         r_hf=np.array([r['r_hf'] for r in rows]),
         decay=np.array([r['decay'] for r in rows]),
         level=lv, BR=BR,
         CB=np.array([r['cb'] for r in rows]),
         is_hit=is_hit, is_echo=is_echo, is_far=is_far, distA=distA, distL=distL)
print()
print('已存 sig/fq1.npz')
