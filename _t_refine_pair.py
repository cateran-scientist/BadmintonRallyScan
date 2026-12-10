"""170 s 实测：第二步精修框 与 第一步框 到底重合到什么程度（只读 JSON，不改生产）。

口径：
  · 框都是归一化坐标，统一换成 640×360 口径像素（×640 / ×360）再算，报告里写明。
  · 同一帧里「一个精修框对应哪个第一步框」不写在数据里（配对是第二步裁图时定的，没落盘），
    这里用**一对一贪心**按框重合度从高到低分配，作为最可能的配对。
  · 输出：重合度分布 / 中心距 / 宽高比 / 各门槛会拒掉多少对 / 按框高分区（远区 h<108 px）。
"""
import json
import sys
from collections import defaultdict

import numpy as np

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
PEOPLE = D['people']
BASE = 'ylp640'


def to_px(b):
    return [b[0] * 640.0, b[1] * 360.0, b[2] * 640.0, b[3] * 360.0]


def iou_contain(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0, 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    ua = aa + bb - inter
    return (inter / ua if ua > 0 else 0.0), (inter / min(aa, bb) if min(aa, bb) > 0 else 0.0)


def analyze(var):
    rows_b = PEOPLE[BASE]
    rows_v = PEOPLE[var]
    n = min(len(rows_b), len(rows_v))
    recs = []           # 每个成功配对一条
    n_box_v = n_box_b = 0
    n_unmatched_v = 0   # 精修框找不到任何第一步框（同帧）
    per_frame_diff = []
    for i in range(n):
        pb = [to_px(p['bbox']) for p in rows_b[i][1]]
        pv = [to_px(p['bbox']) for p in rows_v[i][1]]
        n_box_b += len(pb)
        n_box_v += len(pv)
        per_frame_diff.append(len(pv) - len(pb))
        cand = []
        for j, bv in enumerate(pv):
            for k, bb in enumerate(pb):
                u, c = iou_contain(bv, bb)
                cand.append((u, j, k))
        cand.sort(reverse=True)
        used_v, used_b = set(), set()
        for u, j, k in cand:
            if j in used_v or k in used_b:
                continue
            if u <= 0.02:
                break
            used_v.add(j)
            used_b.add(k)
            bv, bb = pv[j], pb[k]
            cvx, cvy = (bv[0] + bv[2]) / 2, (bv[1] + bv[3]) / 2
            cbx, cby = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
            d = float(np.hypot(cvx - cbx, cvy - cby))
            wb = max(1e-6, bb[2] - bb[0])
            hb = max(1e-6, bb[3] - bb[1])
            recs.append((u, d, d / wb, (bv[2] - bv[0]) / wb, (bv[3] - bv[1]) / hb, hb))
        n_unmatched_v += len(pv) - len(used_v)
    u = np.array([r[0] for r in recs])
    d = np.array([r[1] for r in recs])
    dr = np.array([r[2] for r in recs])
    wr = np.array([r[3] for r in recs])
    hr = np.array([r[4] for r in recs])
    hh = np.array([r[5] for r in recs])
    qs = [1, 5, 10, 25, 50, 75, 90, 99]
    print('\n==== %s：配对 %d 对（第一步 %d 框 / 精修 %d 框，%d 帧）===='
          % (var, len(recs), n_box_b, n_box_v, n))
    print('框重合度  ' + '  '.join('p%d %.3f' % (q, np.percentile(u, q)) for q in qs))
    print('          均值 %.3f  最小 %.3f' % (u.mean(), u.min()))
    print('各门槛以下占比： <0.3 %.2f%%  <0.5 %.2f%%  <0.7 %.2f%%  <0.9 %.2f%%'
          % ((u < 0.3).mean() * 100, (u < 0.5).mean() * 100,
             (u < 0.7).mean() * 100, (u < 0.9).mean() * 100))
    print('中心距(640px) ' + '  '.join('p%d %.2f' % (q, np.percentile(d, q)) for q in qs) +
          '  最大 %.2f' % d.max())
    print('中心距/框宽   ' + '  '.join('p%d %.3f' % (q, np.percentile(dr, q)) for q in qs) +
          '  >0.35 占 %.2f%%' % ((dr > 0.35).mean() * 100))
    print('宽比 %.3f~%.3f（p1 %.3f / p99 %.3f）  高比 %.3f~%.3f（p1 %.3f / p99 %.3f）'
          % (wr.min(), wr.max(), np.percentile(wr, 1), np.percentile(wr, 99),
             hr.min(), hr.max(), np.percentile(hr, 1), np.percentile(hr, 99)))
    print('每帧框数差（精修 − 第一步）：中位 %d，均值 %.3f，最少 %d，最多 %d；一成不变 %.2f%% 帧'
          % (np.median(per_frame_diff), np.mean(per_frame_diff),
             min(per_frame_diff), max(per_frame_diff),
             (np.array(per_frame_diff) == 0).mean() * 100))
    print('精修框在同帧找不到任何第一步框（重合度>0.02）：%d 个（%.2f%%）'
          % (n_unmatched_v, n_unmatched_v / max(1, n_box_v) * 100))
    # 按第一步框高分区：远区 <108 px（任务书 §3.3 的兜底阈值，仅作分区参考）
    for lo, hi, tag in ((0, 60, '远区 框高<60px'), (60, 108, '中区 60~108px'), (108, 1e9, '近区 ≥108px')):
        m = (hh >= lo) & (hh < hi)
        if m.sum() < 5:
            continue
        print('  %-14s %5d 对  重合度中位 %.3f  p10 %.3f  <0.5 占 %.2f%%  中心距中位 %.2f px'
              % (tag, m.sum(), np.median(u[m]), np.percentile(u[m], 10),
                 (u[m] < 0.5).mean() * 100, np.median(d[m])))
    return u, dr


for var in ('ylp640_256', 'ylp640_320'):
    analyze(var)
