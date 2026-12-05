# -*- coding: utf-8 -*-
"""在已保存的整片结果上试各种"短段过滤"规则，看精度/检测率变化"""
import json

R = json.load(open('sig/test_result.json', encoding='utf-8'))
manual = sorted([list(x) for x in R['manual']])
# 去重：重叠/相邻 3s 内的合并
M = []
for a, b in manual:
    if M and a <= M[-1][1] + 3.0:
        M[-1][1] = max(M[-1][1], b)
    else:
        M.append([a, b])
AUTO = R['auto']


def overlaps(a, b):
    return any(min(b, y) - max(a, x) > 0.4 for x, y in M)


rows = []
for g in AUTO:
    tp = overlaps(g['start'], g['end'])
    rows.append((g, tp))

print('人工(去重) %d 段，自动 %d 段' % (len(M), len(AUTO)))
print('%8s %8s %6s %5s %6s %5s %5s  %s' % ('start', 'end', 'dur', 'hits', 'score', 'mot', 'int', 'judge'))
for g, tp in rows:
    print('%8.2f %8.2f %6.2f %5d %6.2f %5.3f %5.2f  %s' % (
        g['start'], g['end'], g['end'] - g['start'], g['hits'], g['score'],
        g['motion'], g['intensity'], 'TP' if tp else 'FP'))

# 检测率：人工里被覆盖的段
def detect_rate(segs):
    hit = [m for m in M if any(min(m[1], g['end']) - max(m[0], g['start']) > 0.4 for g in segs)]
    long_ = [m for m in M if m[1] - m[0] >= 8.0]
    hitl = [m for m in long_ if any(min(m[1], g['end']) - max(m[0], g['start']) > 0.4 for g in segs)]
    return len(hit), len(hitl), len(long_)


def stats(name, segs):
    n = len(segs)
    tp = sum(1 for g in segs if overlaps(g['start'], g['end']))
    h, hl, ln = detect_rate(segs)
    p = tp / n if n else 0
    r = h / len(M)
    f1 = 2 * p * r / (p + r) if p + r else 0
    dur = sum(g['end'] - g['start'] for g in segs)
    print('%-34s segs=%2d  TP=%2d  P=%.3f  R=%d/%d=%.3f  长回合=%d/%d  F1=%.3f  绿条总长=%.0fs'
          % (name, n, tp, p, h, len(M), r, hl, ln, f1, dur))


stats('baseline', AUTO)
cands = [
    ('drop score<2.6 & dur>=3', lambda g: not (g['score'] < 2.6 and g['end'] - g['start'] >= 3.0)),
    ('drop score<2.3 & dur>=2.8', lambda g: not (g['score'] < 2.3 and g['end'] - g['start'] >= 2.8)),
    ('drop dur<3.2 & hits<=2 & int<0.9', lambda g: not (g['end'] - g['start'] < 3.2 and g['hits'] <= 2 and g['intensity'] < 0.9)),
    ('drop dur<3.2 & hits<3', lambda g: not (g['end'] - g['start'] < 3.2 and g['hits'] < 3)),
    ('drop dur<2.6 & hits<3', lambda g: not (g['end'] - g['start'] < 2.6 and g['hits'] < 3)),
    ('drop score<2.55', lambda g: g['score'] >= 2.55),
    ('drop score<2.2', lambda g: g['score'] >= 2.2),
]
for name, f in cands:
    stats(name, [g for g in AUTO if f(g)])
