# -*- coding: utf-8 -*-
"""诊断：人工 vs 自动 的匹配结构（合并/切分/漏检/误检）"""
import json
import numpy as np
import tune_stream as T

S = T.load()
M = sorted([tuple(x) for x in json.load(open('app_state.json', encoding='utf-8'))['p:\\tracknet\\annot.mp4']['manual']])
# 合并人工里重叠/重复的条目
Mm = []
for s, e in M:
    if Mm and s <= Mm[-1][1] + 0.05:
        Mm[-1][1] = max(Mm[-1][1], e)
    else:
        Mm.append([s, e])
M = [tuple(x) for x in Mm]
print('人工（去重）%d 段，总时长 %.1fs' % (len(M), sum(e - s for s, e in M)))

hits = T.hits_of(S)
print('音频击球点 %d 个' % len(hits))


def ov(a, b, c, e):
    return max(0.0, min(b, e) - max(a, c))


# ---- 人工段内部击球间隔 vs 回合间间隔 ----
print('\n=== 回合内击球间隔 ===')
allgaps = []
for s, e in M:
    ts = [t for t, _ in hits if s - 0.2 <= t <= e + 0.2]
    gaps = np.diff(ts) if len(ts) > 1 else np.array([])
    allgaps.extend(gaps.tolist())
    if len(ts) < 3:
        print('  %7.2f-%7.2f 击球 %d 个 %s' % (s, e, len(ts), [round(x, 2) for x in ts]))
allgaps = np.array(allgaps)
if len(allgaps):
    print('  n=%d  p50=%.2f p90=%.2f p95=%.2f p99=%.2f max=%.2f' % (
        len(allgaps), np.percentile(allgaps, 50), np.percentile(allgaps, 90),
        np.percentile(allgaps, 95), np.percentile(allgaps, 99), allgaps.max()))

print('\n=== 回合之间的空白间隔 ===')
gaps = []
for i in range(1, len(M)):
    g = M[i][0] - M[i - 1][1]
    gaps.append(g)
    print('  #%02d→#%02d  %7.2f→%7.2f  gap %5.2f' % (i, i + 1, M[i - 1][1], M[i][0], g))
gaps = np.array(gaps)
print('  p10=%.2f p50=%.2f min=%.2f' % (np.percentile(gaps, 10), np.percentile(gaps, 50), gaps.min()))

# ---- 人工段首尾到最近击球 ----
print('\n=== 人工段首/尾与击球点的关系 ===')
lead, tail = [], []
for s, e in M:
    bef = [t for t, _ in hits if t <= s + 0.3]
    aft = [t for t, _ in hits if t >= e - 0.3]
    lead.append(s - bef[-1] if bef else 9)
    tail.append((aft[0] if aft else e + 9) - e)
print('  首：到上一拍 %.2fs 中位，最多 %.2f' % (np.median(lead), max(lead)))
print('  尾：到下一拍 %.2fs 中位，最多 %.2f' % (np.median(tail), max(tail)))
print('  尾 - 最后一拍（负=结束在最后一拍后多久）:')
print('   ', [round(t, 2) for t in tail[:12]])
