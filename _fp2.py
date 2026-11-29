# -*- coding: utf-8 -*-
"""列出未命中的回合，并对比不同匹配阈值的命中率"""
import json

R = json.load(open('sig/test_result.json', encoding='utf-8'))
manual = sorted([list(x) for x in R['manual']])
M = []
for a, b in manual:
    if M and a <= M[-1][1] + 0.2:
        M[-1][1] = max(M[-1][1], b)
    else:
        M.append([a, b])
AUTO = [(g['start'], g['end']) for g in R['auto']]
print('manual raw %d -> merged %d ; auto %d' % (len(manual), len(M), len(AUTO)))

for th in (0.0, 0.2, 0.4):
    hit = [m for m in M if any(min(m[1], b) - max(m[0], a) > th for a, b in AUTO)]
    print('  阈值 %.1fs -> 命中 %d/%d' % (th, len(hit), len(M)))

print('\n未命中（任何重叠都算命中）：')
for i, (s, e) in enumerate(M, 1):
    best = max([min(e, b) - max(s, a) for a, b in AUTO] + [0])
    if best <= 0.0:
        near = min([abs(s - a) for a, b in AUTO] + [99])
        print('  #%2d %7.2f-%7.2f (%4.2fs) 最近自动段距离 %5.2fs' % (i, s, e, e - s, near))

print('\n只被部分覆盖（<60%%）的回合：')
for i, (s, e) in enumerate(M, 1):
    cov = sum(min(e, b) - max(s, a) for a, b in AUTO if min(e, b) > max(s, a))
    cov = min(cov, e - s)
    if 0 < cov < (e - s) * 0.6:
        print('  #%2d %7.2f-%7.2f (%4.2fs) 覆盖 %4.2fs = %2.0f%%' % (i, s, e, e - s, cov, cov / (e - s) * 100))
