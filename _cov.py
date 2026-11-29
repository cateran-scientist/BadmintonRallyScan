# -*- coding: utf-8 -*-
"""整片覆盖率统计"""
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


def total(xs):
    return sum(b - a for a, b in xs)


def cover(src, dst):
    """src 有多少时间被 dst 覆盖"""
    s = 0.0
    for a, b in src:
        iv = sorted([(max(a, x), min(b, y)) for x, y in dst if min(b, y) > max(a, x)])
        cur = None
        for x, y in iv:
            if cur is None:
                cur = [x, y]
            elif x <= cur[1]:
                cur[1] = max(cur[1], y)
            else:
                s += cur[1] - cur[0]
                cur = [x, y]
        if cur:
            s += cur[1] - cur[0]
    return s


tm, ta = total(M), total(AUTO)
cov = cover(M, AUTO)
print('人工 %d 段 共 %.0fs（占全片 %.0f%%）' % (len(M), tm, tm / 600.63 * 100))
print('自动 %d 段 共 %.0fs（占全片 %.0f%%）' % (len(AUTO), ta, ta / 600.63 * 100))
print('人工被自动覆盖 %.0fs = %.1f%%' % (cov, cov / tm * 100))
print('自动里不属于任何人工回合 %.0fs = %.1f%%' % (ta - cover(AUTO, M), (ta - cover(AUTO, M)) / ta * 100))
print('自动多出来（绿条超出蓝条）总计 %.0fs' % (ta - cov))
