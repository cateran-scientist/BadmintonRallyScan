# -*- coding: utf-8 -*-
"""阶段 U：用频谱流起音函数，逐拍求真实偏移的直方图。

如果标注与真实击球声存在系统性延迟，直方图会在某个偏移上出现尖峰。
同时对比：落地声、人声、以及随机时刻。
"""
import json
import numpy as np
import vp_evt as E
import vp_lib8 as L8

SR = 48000
CLEAN_END = 170.0
st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
HITS = np.array(sorted(float(v) for v in d['hits']))
LAND = np.array(sorted(float(v) for v in d['landings']))
HITS = HITS[HITS < CLEAN_END]
LAND = LAND[LAND < CLEAN_END]

x, sr = E.read_wav('sig/clean48_175s.wav')
L, hop, fb, f = L8.logmel(x, sr)
print('logmel', L.shape)

# 多尺度通量：不同频段分别算，取最大（更敏感）
flux_all = L8.flux_of(L)
fc = fb @ f / np.maximum(fb.sum(axis=1), 1e-9)
groups = {'hi': fc > 3000, 'mid': (fc > 900) & (fc <= 3000), 'lo': fc <= 900}
flux = {}
for name, m in groups.items():
    d_ = np.diff(L[m], axis=1)
    d_[d_ < 0] = 0
    flux[name] = d_.sum(axis=0)

# 归一化到可比尺度
def znorm(v):
    m = np.median(v)
    s = np.percentile(v, 95) - m + 1e-9
    return (v - m) / s


F = np.maximum.reduce([znorm(flux['hi']), znorm(flux['mid']), znorm(flux['lo'])])
F = F - np.median(F)

ms_per = hop / sr * 1000.0


def onset_near(t, rad=0.45):
    """在 t±rad 内找起音函数的峰，返回 (时刻, 强度, 该处是否局部峰)。"""
    i0 = max(0, int((t - rad) * 1000 / ms_per))
    i1 = min(len(F), int((t + rad) * 1000 / ms_per))
    if i1 - i0 < 5:
        return None
    j = i0 + int(np.argmax(F[i0:i1]))
    tt = j * ms_per / 1000.0
    # 局部峰检验：左右各 3 帧都比它低
    a = F[max(0, j - 3):j]
    b = F[j + 1:min(len(F), j + 4)]
    isp = (len(a) == 0 or a.max() <= F[j]) and (len(b) == 0 or b.max() <= F[j])
    return tt, float(F[j]), isp


print('\n=== 逐拍最优起音偏移（±0.45s）===')
for name, arr in (('击球', HITS), ('落地', LAND)):
    offs = []
    vals = []
    isps = []
    for h in arr:
        r = onset_near(h)
        if r:
            offs.append(r[0] - h)
            vals.append(r[1])
            isps.append(r[2])
    offs = np.array(offs)
    vals = np.array(vals)
    isps = np.array(isps)
    hist, edges = np.histogram(offs, bins=np.arange(-0.5, 0.55, 0.05))
    print('  %s (n=%d)：最强起音中位强度 %.2f，是局部峰的比例 %.0f%%'
          % (name, len(offs), np.median(vals), 100 * isps.mean()))
    print('     偏移直方图(0.05s 一格):',
          {('%+.2f' % edges[i]): int(hist[i]) for i in range(len(hist)) if hist[i]})

rng = np.random.default_rng(7)
rand = rng.uniform(3, 167, 200)
offs_r = []
vals_r = []
for h in rand:
    r = onset_near(h)
    if r:
        offs_r.append(r[0] - h)
        vals_r.append(r[1])
print('\n  随机时刻：最强起音中位强度 %.2f' % np.median(vals_r))

# 关键：击球处「起音强度」是否显著高于随机？
hs = np.array([onset_near(h)[1] for h in HITS])
ls = np.array([onset_near(l)[1] for l in LAND])
print('\n  击球处起音强度 p25 %.2f 中位 %.2f p75 %.2f' % tuple(np.percentile(hs, [25, 50, 75])))
print('  落地处起音强度 p25 %.2f 中位 %.2f p75 %.2f' % tuple(np.percentile(ls, [25, 50, 75])))
print('  随机处起音强度 p25 %.2f 中位 %.2f p75 %.2f' % tuple(np.percentile(vals_r, [25, 50, 75])))

# 击球处 ±0.06s 内有没有「起音峰」
n = 0
for h in HITS:
    i0 = int((h - 0.06) * 1000 / ms_per)
    i1 = int((h + 0.06) * 1000 / ms_per)
    if i1 > len(F):
        continue
    seg = F[i0:i1]
    if seg.max() > np.percentile(F, 90):
        n += 1
print('\n  击球 ±0.06s 内起音强度 > 全片 p90 的比例: %d/%d' % (n, len(HITS)))
