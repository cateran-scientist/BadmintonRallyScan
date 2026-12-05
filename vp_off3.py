# -*- coding: utf-8 -*-
"""阶段 T：逐拍最优偏移 + 音频流起点校验。"""
import json
import numpy as np
import vp_evt as E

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
env, hop = E.rms_env(x, sr, win_ms=3.0, hop_ms=1.0)
db = 20 * np.log10(env + 1e-9)


def rise_at(t, back=0.5, fwd=0.04):
    i0 = int((t - fwd) * 1000)
    i1 = int((t + fwd) * 1000)
    j0 = int(max(0, (t - back) * 1000))
    j1 = int(max(j0 + 1, (t - fwd) * 1000))
    if i0 < 0 or i1 >= len(db):
        return np.nan
    return float(db[i0:i1].max() - np.median(db[j0:j1]))


print('=== 逐拍最优偏移（±0.6s 内）===')
offs = np.arange(-0.6, 0.61, 0.01)
for name, arr in (('击球', HITS), ('落地', LAND)):
    best_off = []
    best_val = []
    for h in arr:
        v = np.array([rise_at(h + o) for o in offs])
        i = int(np.nanargmax(v))
        best_off.append(offs[i])
        best_val.append(v[i])
    best_off = np.array(best_off)
    best_val = np.array(best_val)
    print('  %s: 最优偏移中位 %+.2f s, 峰值中位 %.2f dB, |偏移|<0.15s 的占比 %.0f%%'
          % (name, np.median(best_off), np.median(best_val),
             100 * (np.abs(best_off) < 0.15).mean()))
    hist, edges = np.histogram(best_off, bins=np.arange(-0.65, 0.7, 0.1))
    print('     偏移直方图:', {('%+.1f' % edges[i]): int(hist[i]) for i in range(len(hist)) if hist[i]})

print('\n=== 音频流的能量结构诊断 ===')
print('  包络 dB: min %.1f  p10 %.1f  p50 %.1f  p90 %.1f  p99 %.1f  max %.1f'
      % (db.min(), np.percentile(db, 10), np.percentile(db, 50),
         np.percentile(db, 90), np.percentile(db, 99), db.max()))
print('  动态范围(max-p50) = %.1f dB' % (db.max() - np.percentile(db, 50)))
raw = np.abs(x)
print('  波形绝对值: p50 %.5f  p99 %.5f  p99.9 %.5f  max %.5f'
      % (np.percentile(raw, 50), np.percentile(raw, 99), np.percentile(raw, 99.9), raw.max()))

# 逐秒看能量，怀疑有静音段/剪辑
print('\n=== 逐 5 秒的能量（看有没有静音或剪辑）===')
sec = []
for s in range(0, 175, 5):
    i0, i1 = s * 1000, (s + 5) * 1000
    sec.append(np.median(db[i0:i1]))
print('  ', ' '.join('%.0f' % v for v in sec))

print('\n=== 抽 8 个人标击球，打印其邻域包络（-0.3~+0.3s，每 20ms 一列）===')
for h in HITS[:8]:
    i0 = int((h - 0.3) * 1000)
    row = []
    for k in range(30):
        j = i0 + k * 20
        row.append(db[j:j + 20].max() - np.median(db[max(0, j - 500):j]))
    print('  t=%7.2f :' % h, ' '.join('%5.1f' % v for v in row))
