# -*- coding: utf-8 -*-
"""阶段 R：测「标注时刻 → 真实声音时刻」的偏移。

方法：对每个候选偏移 o，统计「人标击球时刻 + o」处的宽带能量抬升。
若存在系统性延迟，曲线会在某个 o 上出现尖峰。
"""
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
print('包络 %d 点, %.1f 点/秒' % (len(db), len(db) / 170))


def rise_at(t, back=0.5, fwd=0.05):
    i0 = int((t - fwd) * 1000)
    i1 = int((t + fwd) * 1000)
    j0 = int(max(0, (t - back) * 1000))
    j1 = int(max(j0 + 1, (t - fwd) * 1000))
    if i0 < 0 or i1 >= len(db):
        return np.nan
    return float(db[i0:i1].max() - np.median(db[j0:j1]))


print('\n=== 击球：扫描偏移 ===')
offs = np.arange(-0.60, 0.60, 0.01)
rs = []
for o in offs:
    v = [rise_at(h + o) for h in HITS]
    rs.append(np.nanmean(v))
rs = np.array(rs)
i = int(np.argmax(rs))
print('  最优偏移 %+.2f s, 平均抬升 %.2f dB' % (offs[i], rs[i]))
top = np.argsort(rs)[::-1][:8]
print('  前 8 名偏移:', [('%+.2f' % offs[k], round(rs[k], 2)) for k in sorted(top)])

print('\n=== 落地：扫描偏移 ===')
rs2 = []
for o in offs:
    v = [rise_at(l + o) for l in LAND]
    rs2.append(np.nanmean(v))
rs2 = np.array(rs2)
j = int(np.argmax(rs2))
print('  最优偏移 %+.2f s, 平均抬升 %.2f dB' % (offs[j], rs2[j]))

print('\n=== 对照：随机时刻 ===')
rng = np.random.default_rng(3)
rand = rng.uniform(2, 168, 300)
rs3 = []
for o in offs:
    v = [rise_at(t + o) for t in rand]
    rs3.append(np.nanmean(v))
rs3 = np.array(rs3)
print('  随机最优偏移 %+.2f s, 平均抬升 %.2f dB' % (offs[int(np.argmax(rs3))], rs3.max()))
print('  随机各偏移平均抬升都在 %.2f~%.2f 之间' % (rs3.min(), rs3.max()))

print('\n=== 曲线抽样 ===')
print('  偏移:', ' '.join('%+.2f' % o for o in offs[::5]))
print('  击球:', ' '.join('%5.2f' % r for r in rs[::5]))
print('  落地:', ' '.join('%5.2f' % r for r in rs2[::5]))
print('  随机:', ' '.join('%5.2f' % r for r in rs3[::5]))

# 是否真的存在可检测的击球？全局最强的 30 个瞬态在哪
ons, _ = E.find_onsets(env, hop, sr, k=3.0, min_gap_ms=80)
t_ons = ons * hop / sr
strength = []
for t in t_ons:
    strength.append(rise_at(t))
strength = np.array(strength)
o2 = np.argsort(strength)[::-1]
print('\n=== 全片最强的 30 个瞬态 ===')
print('  时刻:', np.round(t_ons[o2[:30]], 2))
print('  抬升:', np.round(strength[o2[:30]], 1))
print('  其中离人标击球最近的:', np.round([np.min(np.abs(HITS - t_ons[k])) for k in o2[:30]], 2))
