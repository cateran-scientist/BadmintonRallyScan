# -*- coding: utf-8 -*-
"""阶段 Q：诊断——事件密度 / 结构 / 规范谱形（用数字，不用图）。"""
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

print('=== 1) 击球的时间结构（回合内成串）===')
gaps = np.diff(HITS)
print('  相邻击球间隔: p5 %.2f 中位 %.2f p95 %.2f' %
      (np.percentile(gaps, 5), np.median(gaps), np.percentile(gaps, 95)))
print('  间隔 <2.2s 的有 %d/%d (%.0f%%)' %
      (int((gaps < 2.2).sum()), len(gaps), 100 * (gaps < 2.2).mean()))
print('  间隔 >3.2s 的有 %d 个' % int((gaps > 3.2).sum()))
# 连串长度
runs = 1
rl = []
for g in gaps:
    if g < 2.2:
        runs += 1
    else:
        rl.append(runs)
        runs = 1
rl.append(runs)
print('  连串长度分布:', sorted(rl, reverse=True))

print('\n=== 2) 落地声与击球的时间关系 ===')
dh = []
for l in LAND:
    dh.append(float(np.min(np.abs(HITS - l))))
print('  每个落地声离最近击球的距离:', np.round(dh, 2))
print('  落地声是否都紧跟某拍？', all(x < 1.5 for x in dh))

x, sr = E.read_wav('sig/clean48_175s.wav')
env, hop = E.rms_env(x, sr)

print('\n=== 3) 全片能量环境：事件到底有多少个「真」的？===')
# 用 6dB 以上的局部起伏计数
from numpy.lib.stride_tricks import sliding_window_view
db = 20 * np.log10(env + 1e-9)
rng = db.max() - db.min()
q = np.percentile(db, [10, 50, 90, 99, 99.9])
print('  包络 dB 分位: p10 %.1f  p50 %.1f  p90 %.1f  p99 %.1f  p99.9 %.1f (max %.1f)'
      % (q[0], q[1], q[2], q[3], q[4], db.max()))

# 在人标击球处的包络抬升（相对本底）
ons, _ = E.find_onsets(env, hop, sr, k=1.4, min_gap_ms=60)
t_ons = ons * hop / sr
print('  松阈值候选 %d 个（%.1f/秒）' % (len(t_ons), len(t_ons) / 170))


def local_rise(t, w=0.25):
    i0 = int(max(0, (t - w) * sr / hop))
    i1 = int(min(len(env), (t + w) * sr / hop))
    j0 = int(max(0, (t - 1.2) * sr / hop))
    j1 = int(max(1, (t - 0.3) * sr / hop))
    return float(db[i0:i1].max() - np.median(db[j0:j1]))


hr = np.array([local_rise(h) for h in HITS])
lr = np.array([local_rise(l) for l in LAND])
# 随机时刻
rng2 = np.random.default_rng(1)
rr = np.array([local_rise(t) for t in rng2.uniform(2, 168, 200)])
print('\n  人标击球处的抬升: p5 %.1f 中位 %.1f p95 %.1f' %
      (np.percentile(hr, 5), np.median(hr), np.percentile(hr, 95)))
print('  落地声处的抬升  : p5 %.1f 中位 %.1f p95 %.1f' %
      (np.percentile(lr, 5), np.median(lr), np.percentile(lr, 95)))
print('  随机时刻的抬升  : p5 %.1f 中位 %.1f p95 %.1f' %
      (np.percentile(rr, 5), np.median(rr), np.percentile(rr, 95)))

print('\n=== 4) 「抬升」这个量本身的判别力（击球 vs 随机）===')
for thr in (6, 9, 12, 15, 18, 21):
    tp = int((hr >= thr).sum())
    fp = int((rr >= thr).sum())
    print('  抬升≥%2ddB: 击球 %2d/%2d (%.0f%%)   随机时刻 %3d/200 (%.0f%%)'
          % (thr, tp, len(hr), 100 * tp / len(hr), fp, 100 * fp / 200))
