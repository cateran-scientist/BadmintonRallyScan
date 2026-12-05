# -*- coding: utf-8 -*-
"""阶段 A：在 0-170s 干净段上建立「击球 / 落地 / 其它」三类事件库。"""
import json
import numpy as np
import vp_evt as E

STATE = 'app_state.json'
W48 = 'sig/clean48_175s.wav'

st = json.load(open(STATE, encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
HITS = np.array(sorted(float(v) for v in d['hits']))
LAND = np.array(sorted(float(v) for v in d.get('landings') or []))
print('人标击球 %d 个，落地声 %d 个' % (len(HITS), len(LAND)))
print('击球范围 %.2f-%.2f' % (HITS.min(), HITS.max()))
print('落地范围 %.2f-%.2f' % (LAND.min(), LAND.max()))

# 只用干净段（用户确认前 2:50 音频干净）
CLEAN_END = 175.0
HITS = HITS[HITS < CLEAN_END]
LAND = LAND[LAND < CLEAN_END]
print('--- 干净段(0-%.0fs)内：击球 %d 个，落地 %d 个 ---' % (CLEAN_END, len(HITS), len(LAND)))

x, sr = E.read_wav(W48)
print('音频 %d 样本 / %.2fs / %dHz' % (len(x), len(x) / sr, sr))

env, hop = E.rms_env(x, sr)
ons, strength = E.find_onsets(env, hop, sr, k=1.4, min_gap_ms=60)
t_ons = ons * hop / sr
print('检测到 %d 个声音事件' % len(t_ons))

# 标注：每个事件归到 hit / land / other
def nearest(arr, t):
    if len(arr) == 0:
        return 9e9
    return float(np.min(np.abs(arr - t)))

ev = []
for i, t in enumerate(t_ons):
    dh = nearest(HITS, t)
    dl = nearest(LAND, t)
    lab = 'other'
    if dh <= 0.35 and dh <= dl:
        lab = 'hit'
    elif dl <= 0.35:
        lab = 'land'
    wf = E.wave_features(x, sr, t)
    sf = E.spec_features(x, sr, t)
    if wf is None or sf is None:
        continue
    rec = dict(t=float(t), label=lab, dh=dh, dl=dl, **wf)
    rec['bands'] = sf['bands'].tolist()
    for k in ('centroid', 'flat', 'hf', 'lf', 'dmax', 'dmean'):
        rec[k] = sf[k]
    ev.append(rec)

from collections import Counter
print(Counter(e['label'] for e in ev))

# 覆盖率：人标击球附近有没有事件
cov = [nearest(t_ons, h) for h in HITS]
cov = np.array(cov)
print('击球 ±0.05s 内有事件: %d/%d' % (int((cov <= 0.05).sum()), len(HITS)))
print('击球 ±0.10s 内有事件: %d/%d' % (int((cov <= 0.10).sum()), len(HITS)))
print('击球 ±0.20s 内有事件: %d/%d' % (int((cov <= 0.20).sum()), len(HITS)))
print('击球 ±0.35s 内有事件: %d/%d' % (int((cov <= 0.35).sum()), len(HITS)))
print('最差 10 个间隔:', np.sort(cov)[-10:].round(3))
covl = np.array([nearest(t_ons, l) for l in LAND])
print('落地 ±0.15s 内有事件: %d/%d' % (int((covl <= 0.15).sum()), len(LAND)))

json.dump(ev, open('sig/ev_lib.json', 'w'), ensure_ascii=False)
print('已保存 sig/ev_lib.json')
