# -*- coding: utf-8 -*-
"""阶段 K：短窗高分辨率冲击分析评估 + 导出可听样本。"""
import json
import wave
import os
import numpy as np
import vp_evt as E
import vp_imp as IM
import vp_short as SH

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
HITS = np.array(sorted(float(v) for v in d['hits']))
LAND = np.array(sorted(float(v) for v in d['landings']))
HITS = HITS[HITS < CLEAN_END]
LAND = LAND[LAND < CLEAN_END]

x, sr = E.read_wav('sig/clean48_175s.wav')
print('算短窗频谱矩阵...')
f, S = SH.band_power(x, sr)
print('矩阵', S.shape, '窗 %.2fms' % (SH.WIN / sr * 1000))

L, hop = IM.logmel(x, sr)
flux = IM.spectral_flux(L)
peaks, _ = IM.peak_pick(flux, hop, sr, k=1.6, bg_ms=260, min_gap_ms=70)
t_peaks = (peaks * hop + IM.NFFT / 2) / sr

rows = []
for t in t_peaks:
    fe = SH.short_win_feats(x, sr, t, f, S)
    if fe:
        dh = float(np.min(np.abs(HITS - t)))
        dl = float(np.min(np.abs(LAND - t)))
        r = dict(t=float(t), dh=dh, dl=dl, **fe)
        r['label'] = 'hit' if (dh <= 0.10 and dh <= dl) else ('land' if dl <= 0.10 else 'other')
        rows.append(r)

from collections import Counter
print('起音 %d 个：' % len(rows), Counter(r['label'] for r in rows))
json.dump(rows, open('sig/short_rows.json', 'w'), ensure_ascii=False)

H = [r for r in rows if r['label'] == 'hit']
Lr = [r for r in rows if r['label'] == 'land']
O = [r for r in rows if r['label'] == 'other']


def auc(pos, neg):
    a = np.array(pos)[:, None]
    b = np.array(neg)[None, :]
    return float(((a > b).astype(float) + 0.5 * (a == b)).mean())


FIELDS = ['attack_ms', 'imp_all', 'imp_hf', 'imp_mid', 'imp_low',
          'centroid', 'flat', 'hf_frac', 'max_slope', 'decay_ms', 'peak_db']
print('\n%-14s %10s %10s %10s %9s' % ('特征', 'hit中位', 'land中位', 'other中位', 'AUC'))
print('-' * 56)
for fl in FIELDS:
    a = np.median([r[fl] for r in H])
    b = np.median([r[fl] for r in Lr])
    c = np.median([r[fl] for r in O])
    print('%-14s %10.3f %10.3f %10.3f %9.3f' % (fl, a, b, c, auc([r[fl] for r in H], [r[fl] for r in O])))

# ---------- 导出可听样本 ----------
os.makedirs('sig/clips2', exist_ok=True)


def export(name, times, pre=0.15, post=0.30):
    out = []
    for k, t in enumerate(times):
        i0 = max(0, int((t - pre) * SR))
        i1 = min(len(x), int((t + post) * SR))
        seg = (x[i0:i1] * 32767).astype(np.int16)
        p = 'sig/clips2/%s_%02d_t%06.2f.wav' % (name, k, t)
        w = wave.open(p, 'wb')
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(seg.tobytes())
        w.close()
        out.append(p)
    return out


hit_times = [r['t'] for r in H[:10]]
land_times = [r['t'] for r in Lr[:10]]
# 候选球鞋声：高频占比高、离击球/落地远、能量中等
shoe = []
for r in O:
    if r['hf_frac'] < 0.35:
        continue
    if r['dh'] < 1.0 or r['dl'] < 1.0:
        continue
    shoe.append(r)
shoe.sort(key=lambda r: -r['hf_frac'])
shoe_times = [r['t'] for r in shoe[:10]]
print('\n候选球鞋声（高频占比高且远离击球/落地）: %d 个，导出前 10' % len(shoe))

p1 = export('HIT', hit_times)
p2 = export('LAND', land_times)
p3 = export('SHOE', shoe_times)
json.dump(dict(hit=p1, land=p2, shoe=p3), open('sig/clips2.json', 'w'), ensure_ascii=False, indent=1)
print('导出完成')
