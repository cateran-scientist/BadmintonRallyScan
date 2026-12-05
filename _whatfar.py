"""诊断远处 321 个「干扰」到底是什么。

三种可能：
  A) 击球的回声/余音（同一击球的一部分）—— 应该合并掉
  B) 用户漏标的真击球 —— 应该算进正样本
  C) 真的干扰（球鞋/人声/观众/邻场）—— 应该被过滤掉

判据：峰值对齐后的频谱形状 vs 三类模板（人标击球 / 球鞋锚点 / 远处干扰自身）。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
L = np.array(sorted(float(x) for x in d.get('landings') or []))
L = L[L < CLEAN_END]

z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; DEC = z['decay']; DUR = z['dur']; SHP = z['sharp']
BANDS = z['bands']; is_far = z['is_far']; distA = z['distA']

# 击球本体
body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True

print('=== 持续时间(dur)对比：这是区分击球 vs 球鞋的核心 ===')
for name, m in (('击球本体', body), ('紧邻击球(回声)', (~body) & (~is_far)), ('远处干扰', is_far)):
    if m.sum() == 0:
        continue
    print('  %-14s n=%3d  dur: p10 %5.1f  中位 %6.1f  p90 %6.1f ms'
          % (name, int(m.sum()), np.percentile(DUR[m], 10), np.median(DUR[m]), np.percentile(DUR[m], 90)))

print()
print('=== 远处干扰按「持续时间」分层：短促的(像击球) vs 长的(像球鞋) ===')
for lo, hi, tag in ((0, 40, '极短 <40ms'), (40, 80, '短 40-80ms'), (80, 150, '中 80-150ms'),
                    (150, 1e9, '长 >150ms')):
    m = is_far & (DUR >= lo) & (DUR < hi)
    print('  %-14s %3d 个   峰值中位 %.3f' % (tag, int(m.sum()), np.median(LEVEL[m]) if m.sum() else 0))

# ---- 频谱模板匹配 ----
print()
print('=== 频谱形状模板（峰值对齐，20 段 log 频带，归一化）===')


def norm_spec(b):
    v = b - b.mean()
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


hit_specs = np.array([norm_spec(BANDS[i]) for i in np.flatnonzero(body)])
far_idx = np.flatnonzero(is_far)
far_specs = np.array([norm_spec(BANDS[i]) for i in far_idx])
hit_mean = hit_specs.mean(0)

# 球鞋锚点：重新算 0.2~0.7s 的谱（复用 final1 的逻辑太繁，这里直接用宽带频带近似）
print('  击球模板（各频带相对均值）:')
print('   ', ' '.join('%5.1f' % v for v in hit_mean))

# 远处干扰里，与击球模板最像的 top10
sims = far_specs @ hit_mean
o = np.argsort(-sims)
print()
print('  远处干扰中「频谱最像击球」的 15 个:')
for k in o[:15]:
    i = far_idx[k]
    print('    t=%7.2f 相似度 %.3f  dur %6.1fms decay %5.1fms 峰值 %.3f 距最近击球 %.1fs'
          % (TP[i], sims[k], DUR[i], DEC[i], LEVEL[i], distA[i]))

print()
print('  远处干扰中「频谱最不像击球」的 8 个:')
for k in o[-8:]:
    i = far_idx[k]
    print('    t=%7.2f 相似度 %.3f  dur %6.1fms decay %5.1fms 峰值 %.3f 距最近击球 %.1fs'
          % (TP[i], sims[k], DUR[i], DEC[i], LEVEL[i], distA[i]))

print()
print('=== 相似度分布 ===')
print('  击球本体 vs 击球模板: 中位 %.3f（自相似，应接近1）' % np.median(hit_specs @ hit_mean))
print('  远处干扰 vs 击球模板: 中位 %.3f  p90 %.3f' % (np.median(sims), np.percentile(sims, 90)))
for th in (0.5, 0.6, 0.7, 0.8):
    m = sims >= th
    print('    相似度>=%.1f 的远处干扰: %d 个  其中 dur 中位 %.1fms'
          % (th, int(m.sum()), np.median(DUR[far_idx[m]]) if m.sum() else 0))
