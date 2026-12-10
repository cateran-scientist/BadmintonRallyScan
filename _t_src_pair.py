"""用落盘的 src 字段真量「精修框 vs 第一步框」，不再靠同帧最近邻倒推。

对比两种口径：
  A  真配对：按 src（落盘来源索引）把每个精修框和它的第一步框对上；
  B  旧口径：同帧一对一最近匹配（src 没落盘时的替代）。
并统计 dropped（foot_out / nms）与 second_miss。
用法：venv/Scripts/python.exe _t_src_pair.py [变体，默认 ylp640_256]
"""
import json
import sys

import numpy as np

VAR = sys.argv[1] if len(sys.argv) > 1 else 'ylp640_256'
D = json.load(open('pose_exp_results.json', encoding='utf-8'))
P = D['people'][VAR]
DROP = D.get('dropped', {}).get(VAR, [])
MISS = D.get('second_miss', [])


def px(b):
    return [b[0] * 640, b[1] * 360, b[2] * 640, b[3] * 360]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    if it <= 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return it / (aa + bb - it)


print('变体 %s  帧数 %d' % (VAR, len(P)))
if 'src' not in (P[0][1][0] if P[0][1] else {}):
    raise SystemExit('这份数据没有 src 字段（是旧数据），请先重跑 pose_exp.py')

U, WR, HR, CD, N = [], [], [], [], 0
same_frame_src = 0
for t, people in P:
    N += len(people)
    for p in people:
        a, b = px(p['bbox']), px(p['src_bbox'])
        U.append(iou(a, b))
        WR.append((a[2] - a[0]) / max(1e-6, b[2] - b[0]))
        HR.append((a[3] - a[1]) / max(1e-6, b[3] - b[1]))
        CD.append(abs((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2))
    srcs = [p['src'] for p in people]
    if len(srcs) != len(set(srcs)):
        same_frame_src += 1

U, WR, HR, CD = map(np.array, (U, WR, HR, CD))
print('输出框 %d 个' % N)
print('真配对（按 src）框重合度：中位 %.3f  p10 %.3f  p1 %.3f  最小 %.3f'
      % (np.median(U), np.percentile(U, 10), np.percentile(U, 1), U.min()))
for th in (0.3, 0.5, 0.6, 0.7):
    print('  重合度 <%s：%4d 个（%.2f%%）' % (th, (U < th).sum(), (U < th).mean() * 100))
print('  宽比 p1 %.3f / 中位 %.3f / p99 %.3f；越出 [0.75,1.35] 的 %d 个（%.2f%%）'
      % (np.percentile(WR, 1), np.median(WR), np.percentile(WR, 99),
         ((WR < 0.75) | (WR > 1.35)).sum(), ((WR < 0.75) | (WR > 1.35)).mean() * 100))
print('  高比 p1 %.3f / 中位 %.3f / p99 %.3f'
      % (np.percentile(HR, 1), np.median(HR), np.percentile(HR, 99)))
print('  框中心横向差：中位 %.2f px，p90 %.2f px（640 口径）'
      % (np.median(CD), np.percentile(CD, 90)))
print('同帧出现重复 src 的帧数：%d（应为 0；不为 0 说明一个第一步框产出了两只精修框）'
      % same_frame_src)

# 被丢掉的
reasons = {}
srcs_drop = set()
for t, ds in DROP:
    for d in ds:
        reasons[d['reason']] = reasons.get(d['reason'], 0) + 1
        srcs_drop.add((round(t, 3), d['src']))
print('被丢掉 %d 个：%s' % (sum(reasons.values()), reasons))
print('第二步漏检 %d 次' % len(MISS))
