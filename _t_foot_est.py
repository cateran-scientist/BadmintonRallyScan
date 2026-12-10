# -*- coding: utf-8 -*-
"""为「踝缺失时用骨架估全框人形的框底线」标定比例，并统计躯干/脚踝缺失的规模。

口径与去重判据一致（_t_metric_split2.py）：
  关节可信 = 该点 conf ≥ 0.4；躯干 = 肩中点(5,6) 到 髋中点(11,12)，长度 > 3 px。
  脚踝可信 = conf ≥ 0.2（_foot_point 的老口径）。

要标定的量（只在「脚踝可信」的检测上量，它们是真·完整人形）：
  r_box  = (框底 y − 肩中点 y) / 躯干长
  r_ank  = (两踝中点 y − 肩中点 y) / 躯干长
  半身框（框底明显高于踝）占比、以及这些框 r_box 是否离群。
"""
import json, statistics
D = json.load(open('P:/tracknet/pose_exp_results.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
W, H = 640, 360


def px(q):
    return q[0] * W, q[1] * H


def mid(k, i, j, cmin):
    if k[i][2] >= cmin and k[j][2] >= cmin:
        return ((k[i][0] + k[j][0]) / 2 * W, (k[i][1] + k[j][1]) / 2 * H)
    return None


n = 0
n_torso = 0
n_ankle = 0
n_ankle_noTorso = 0
r_box, r_ank = [], []
r_box_by = {}
rows_n = 0
for t, ds in rows:
    for p in ds:
        n += 1
        b, k = p['bbox'], p['kpts']
        sh, hp = mid(k, 5, 6, 0.4), mid(k, 11, 12, 0.4)
        torso = None
        if sh and hp:
            L = ((sh[0] - hp[0]) ** 2 + (sh[1] - hp[1]) ** 2) ** 0.5
            if L > 3:
                torso = L
        if torso:
            n_torso += 1
        has_ank = k[15][2] >= 0.2 and k[16][2] >= 0.2
        if has_ank:
            n_ankle += 1
            if not torso:
                n_ankle_noTorso += 1
            else:
                by = b[3] * H
                ay = (k[15][1] + k[16][1]) / 2 * H
                if by > ay - 40:      # 框底不该比踝高太多，否则是半截框
                    r_box.append((by - sh[1]) / torso)
                    r_ank.append((ay - sh[1]) / torso)
                    bh = (b[3] - b[1]) * H
                    r_box_by.setdefault(round(bh / 100) * 100, []).append((by - sh[1]) / torso)

print('检测总数 %d' % n)
print('  躯干可算 %d (%.1f%%)  躯干算不出 %d' % (n_torso, 100.0 * n_torso / n, n - n_torso))
print('  两踝可信(≥0.2) %d (%.1f%%)  其中躯干算不出 %d' % (n_ankle, 100.0 * n_ankle / n, n_ankle_noTorso))
print('  踝缺失 %d (%.1f%%)' % (n - n_ankle, 100.0 * (n - n_ankle) / n))
if r_box:
    r_box.sort(); r_ank.sort()
    q = lambda a, p: a[min(len(a) - 1, int(p * len(a)))]
    print('\n完整人形（踝可信且框底不比踝高 40px 以上）%d 条：' % len(r_box))
    print('  r_box=(框底−肩)/躯干长   中位 %.3f  [5%% %.3f, 95%% %.3f]' % (q(r_box, .5), q(r_box, .05), q(r_box, .95)))
    print('  r_ank=(踝−肩)/躯干长     中位 %.3f  [5%% %.3f, 95%% %.3f]' % (q(r_ank, .5), q(r_ank, .05), q(r_ank, .95)))
print('\n按框高分组（框底相对肩的比，中位）：')
for h in sorted(r_box_by):
    a = sorted(r_box_by[h])
    print('  %4d~%4d px  n=%5d  中位 %.3f' % (h, h + 100, len(a), a[len(a) // 2]))
