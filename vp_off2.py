# -*- coding: utf-8 -*-
"""阶段 S：宽范围偏移扫描 + 与视频画面的交叉验证。"""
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


print('=== 宽范围偏移扫描 (-3s ~ +3s) ===')
offs = np.arange(-3.0, 3.01, 0.02)
rs = np.array([np.nanmean([rise_at(h + o) for h in HITS]) for o in offs])
rs_l = np.array([np.nanmean([rise_at(l + o) for l in LAND]) for o in offs])
rng = np.random.default_rng(5)
rand = rng.uniform(3, 167, 300)
rs_r = np.array([np.nanmean([rise_at(t + o) for t in rand]) for o in offs])
print('  击球最优: %+.2f s (%.2f dB)' % (offs[np.argmax(rs)], rs.max()))
print('  落地最优: %+.2f s (%.2f dB)' % (offs[np.argmax(rs_l)], rs_l.max()))
print('  随机最优: %+.2f s (%.2f dB)' % (offs[np.argmax(rs_r)], rs_r.max()))
print('  击球曲线 p95=%.2f max=%.2f；随机 p95=%.2f max=%.2f'
      % (np.percentile(rs, 95), rs.max(), np.percentile(rs_r, 95), rs_r.max()))
top = np.argsort(rs)[::-1][:6]
print('  击球抬升前 6 名偏移:', [(round(float(offs[k]), 2), round(float(rs[k]), 2)) for k in sorted(top)])

print('\n=== 击球标注 vs 落地标注：处在什么类型的音频环境 ===')
# 用「有清晰瞬态」定义强事件
ons, _ = E.find_onsets(env, hop, sr, k=3.0, min_gap_ms=80)
t_ons = ons * hop / sr
strong = [t for t in t_ons if rise_at(t) >= 5.0]
strong = np.array(strong)
print('  强瞬态（抬升≥5dB）%d 个，%.1f/秒' % (len(strong), len(strong) / 170))
if len(strong):
    dh = np.array([np.min(np.abs(strong - h)) for h in HITS])
    dl = np.array([np.min(np.abs(strong - l)) for l in LAND])
    print('  击球离最近强瞬态: p10 %.2f 中位 %.2f p90 %.2f'
          % (np.percentile(dh, 10), np.median(dh), np.percentile(dh, 90)))
    print('  落地离最近强瞬态: p10 %.2f 中位 %.2f p90 %.2f'
          % (np.percentile(dl, 10), np.median(dl), np.percentile(dl, 90)))
    print('  击球在强瞬态 ±0.1s 内的: %d/%d' % (int((dh <= 0.1).sum()), len(HITS)))
    print('  落地在强瞬态 ±0.1s 内的: %d/%d' % (int((dl <= 0.1).sum()), len(LAND)))

print('\n=== 击球之间的间隔 vs 强瞬态的间隔（谁更像「一次击球」）===')
print('  强瞬态间隔中位 %.2f s' % (np.median(np.diff(strong)) if len(strong) > 2 else np.nan))
print('  击球标注间隔中位 %.2f s' % np.median(np.diff(HITS)))
