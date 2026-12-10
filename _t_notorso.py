# -*- coding: utf-8 -*-
"""查「躯干算不出」的 20 个框：它们是谁、是不是同帧另一框的重复、丢掉会不会伤到真人。"""
import json, itertools
D = json.load(open('P:/tracknet/pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
W, H = 640, 360
key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def contain(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    return (it / min(area(a), area(b))) if it > 0 else 0.0


def torso(p):
    k = p['kpts']
    ok = lambda i, j: k[i][2] >= 0.4 and k[j][2] >= 0.4
    if not (ok(5, 6) and ok(11, 12)):
        return None
    sh = ((k[5][0] + k[6][0]) / 2 * W, (k[5][1] + k[6][1]) / 2 * H)
    hp = ((k[11][0] + k[12][0]) / 2 * W, (k[11][1] + k[12][1]) / 2 * H)
    L = ((sh[0] - hp[0]) ** 2 + (sh[1] - hp[1]) ** 2) ** 0.5
    return L if L > 3 else None


bad = []
for f in range(min(len(rows), len(gts))):
    ds = rows[f][1]
    for i, p in enumerate(ds):
        if torso(p):
            continue
        who = gts[f].get(key(p['bbox']))
        # 同帧另一个框是否包住它
        best = None
        for j, q in enumerate(ds):
            if j == i:
                continue
            c = contain(p['bbox'], q['bbox'])
            if best is None or c > best[0]:
                best = (c, j, q, gts[f].get(key(q['bbox'])))
        bad.append((f, i, who, p, best))

print('躯干算不出的框 %d 个：' % len(bad))
for f, i, who, p, best in bad:
    c, j, q, wq = best
    print('  %6.2fs #%d 分 %.2f 高 %3.0fpx | 标注=%s | 同帧最近框 #%d 包含 %.2f 分 %.2f 标注=%s'
          % (f / 30, i, p['score'], (p['bbox'][3] - p['bbox'][1]) * H,
             names[who] if who is not None and who >= 0 else ('未标' if who is None else '未归人'),
             j, c, q['score'], names[wq] if wq is not None and wq >= 0 else ('未标' if wq is None else '未归人')))

# 31 对同人里，有多少对是「一方躯干算不出」
same_pairs = 0
same_pairs_noT = 0
for f in range(min(len(rows), len(gts))):
    ds = rows[f][1]
    lab = [gts[f].get(key(p['bbox'])) for p in ds]
    for i, j in itertools.combinations(range(len(ds)), 2):
        if lab[i] is None or lab[j] is None or lab[i] < 0 or lab[j] < 0:
            continue
        if lab[i] != lab[j]:
            continue
        if contain(ds[i]['bbox'], ds[j]['bbox']) < 0.85 and contain(ds[j]['bbox'], ds[i]['bbox']) < 0.85:
            continue
        same_pairs += 1
        if not torso(ds[i]) or not torso(ds[j]):
            same_pairs_noT += 1
print('\n同人重叠对 %d，其中一方躯干算不出 %d' % (same_pairs, same_pairs_noT))
