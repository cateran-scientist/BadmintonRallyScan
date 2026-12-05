# -*- coding: utf-8 -*-
"""阶段 C：精确定位 + 物理特征重提取。

要点：
1) 每个标注只认「最近的那一个事件」，其余算别的（避免标签稀释）
2) 测「按键时刻 - 声音时刻」的偏移分布
3) 特征改用 RMS 包络（不是原始波形瞬时跳变），物理意义更稳
"""
import json
import numpy as np
import vp_evt as E

CLEAN_END = 175.0
st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
HITS = np.array(sorted(float(v) for v in d['hits']))
LAND = np.array(sorted(float(v) for v in d['landings']))
HITS = HITS[HITS < CLEAN_END]
LAND = LAND[LAND < CLEAN_END]

x, sr = E.read_wav('sig/clean48_175s.wav')
env, hop = E.rms_env(x, sr)
ons, _ = E.find_onsets(env, hop, sr, k=1.4, min_gap_ms=60)
t_ons = ons * hop / sr

# ---------- 1) 标签偏移：声音 vs 按键 ----------
off_h = []
for h in HITS:
    off_h.append(float(t_ons[np.argmin(np.abs(t_ons - h))] - h))
off_h = np.array(off_h)
off_l = []
for l in LAND:
    off_l.append(float(t_ons[np.argmin(np.abs(t_ons - l))] - l))
off_l = np.array(off_l)
print('=== 标签偏移（最近事件时刻 - 标注时刻）===')
print('击球: 中位 %+.3fs  均值 %+.3f  p10 %+.3f p90 %+.3f  |绝对值|中位 %.3f'
      % (np.median(off_h), off_h.mean(), np.percentile(off_h, 10), np.percentile(off_h, 90),
         np.median(np.abs(off_h))))
print('落地: 中位 %+.3fs  |绝对值|中位 %.3f' % (np.median(off_l), np.median(np.abs(off_l))))

# ---------- 2) 物理特征 ----------
def env_features(t0):
    """基于 1ms RMS 包络的时域冲击特征。"""
    i0 = int(max(0, (t0 - 0.12) * sr))
    i1 = int(min(len(x), (t0 + 0.30) * sr))
    j0 = int(max(0, (t0 - 0.12) * sr / hop))
    j1 = int(min(len(env), (t0 + 0.30) * sr / hop))
    e = env[j0:j1]
    if len(e) < 50:
        return None
    pk = int(np.argmax(e))
    amp = e[pk]
    if amp < 1e-5:
        return None
    # 上升：峰前从 20% 到 80%
    def back(frac):
        for j in range(pk, -1, -1):
            if e[j] <= amp * frac:
                return j
        return 0
    def fwd(frac):
        for j in range(pk, len(e)):
            if e[j] <= amp * frac:
                return j
        return len(e) - 1
    a20, a80 = back(0.20), back(0.80)
    attack_ms = (a80 - a20) * hop / sr * 1000.0
    a80f = fwd(0.80)
    fall_ms = (a80f - pk) * hop / sr * 1000.0
    d20 = fwd(0.20)
    dur_ms = (d20 - pk) * hop / sr * 1000.0
    # 峰前本底
    b = e[max(0, a20 - 12):max(1, a20)]
    base = float(np.median(b)) if len(b) else 1e-6
    snr = 20 * np.log10(max(amp, 1e-9) / max(base, 1e-9))
    # 峰值锐度：峰前 5ms 的最大上升斜率（dB/ms）
    w = e[max(0, pk - 6):pk + 1]
    if len(w) > 2:
        sl = np.diff(np.log10(w + 1e-9))
        sharp = float(sl.max() * 20 / (hop / sr * 1000.0))
    else:
        sharp = 0.0
    return dict(attack_ms=attack_ms, fall_ms=fall_ms, dur_ms=dur_ms,
                env_snr=snr, sharp=sharp, env_pk=amp)


def spec2(t0):
    """更细的频谱：低/中/高三段占比 + 谱平坦度 + 质心 + 峰值频带。"""
    i0 = int(max(0, (t0 - 0.01) * sr))
    i1 = int(min(len(x), (t0 + 0.09) * sr))
    seg = x[i0:i1]
    if len(seg) < 1024:
        return None
    n = len(seg)
    w = np.hanning(n)
    cur = np.abs(np.fft.rfft(seg * w)) ** 2
    f = np.fft.rfftfreq(n, 1.0 / sr)
    # 本底
    b1 = int(max(1, (t0 - 0.02) * sr))
    pre = x[max(0, b1 - n):b1]
    if len(pre) < n:
        pre = np.concatenate([np.zeros(n - len(pre)), pre])
    pre_spec = np.abs(np.fft.rfft(pre * w)) ** 2
    m = (f >= 150) & (f < 8000)
    cur_m, pre_m, fm = cur[m], pre_spec[m], f[m]
    r = cur_m / (pre_m + 1e-12)
    tot = max(r.sum(), 1e-12)
    low = float(r[fm < 800].sum() / tot)
    mid = float(r[(fm >= 800) & (fm < 3000)].sum() / tot)
    high = float(r[fm >= 3000].sum() / tot)
    pw = cur_m + 1e-12
    centroid = float((fm * pw).sum() / pw.sum())
    flat = float(np.exp(np.log(pw).mean()) / pw.mean())
    # 谱峰所在频带（24 对数带）
    ef = np.geomspace(150, 8000, 25)
    bandp = []
    for i in range(24):
        mm = (fm >= ef[i]) & (fm < ef[i + 1])
        bandp.append(float(pw[mm].sum()) if mm.any() else 0.0)
    bp = np.array(bandp)
    pk_band = int(np.argmax(bp))
    # 高频能量集中度：>4kHz 的占比
    vhi = float(r[fm >= 4000].sum() / tot)
    return dict(low=low, mid=mid, high=high, centroid=centroid, flat=flat,
                pk_band=pk_band, vhi=vhi, bands=bp.tolist())


rows = []
for t in t_ons:
    ef_ = env_features(t)
    sp = spec2(t)
    if ef_ is None or sp is None:
        continue
    r = dict(t=float(t), **ef_)
    r.update({k: v for k, v in sp.items() if k != 'bands'})
    r['bands'] = sp['bands']
    rows.append(r)

T = np.array([r['t'] for r in rows])


def nearest_idx(arr, t):
    return int(np.argmin(np.abs(arr - t)))


# 精确定义：每个标注只认最近事件
hit_i = set()
for h in HITS:
    hit_i.add(nearest_idx(T, h))
land_i = set()
for l in LAND:
    j = nearest_idx(T, l)
    if j not in hit_i:
        land_i.add(j)
for i, r in enumerate(rows):
    if i in hit_i:
        r['label'] = 'hit'
    elif i in land_i:
        r['label'] = 'land'
    else:
        r['label'] = 'other'

from collections import Counter
print('\n精确定义后:', Counter(r['label'] for r in rows))
print('hit 事件数 %d / 人标 %d 拍' % (len(hit_i), len(HITS)))
print('land 事件数 %d / 人标 %d' % (len(land_i), len(LAND)))

json.dump(rows, open('sig/ev_lib2.json', 'w'), ensure_ascii=False)
print('已保存 sig/ev_lib2.json')
