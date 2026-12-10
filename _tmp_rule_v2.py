# -*- coding: utf-8 -*-
"""只读：把「躯干算不出」的 20 个框逐条过一遍候选规则，看哪一档恰好丢掉该丢的、留下该留的。"""
import json

W, H = 640, 360
D = json.load(open('P:/tracknet/pose_exp_results.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
key = lambda b: ','.join('%.6f' % x for x in b)


def torso_ok(p):
    k = p.get('kpts')
    if not k or len(k) < 17:
        return True
    return all(k[i][2] >= 0.4 for i in (5, 6, 11, 12))


def geom(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * W
    iy = max(0.0, min(ay2, by2) - max(ay1, by1)) * H
    inter = ix * iy
    aa = (ax2 - ax1) * W * (ay2 - ay1) * H
    ab = (bx2 - bx1) * W * (by2 - by1) * H
    cont = inter / min(aa, ab) if min(aa, ab) > 0 else 0.0
    hr = (a[3] - a[1]) / (b[3] - b[1]) if (b[3] - b[1]) > 0 else 9
    return cont, hr


cases = []
for f, r in enumerate(rows):
    for p in r[1]:
        if torso_ok(p):
            continue
        best = None
        for q in r[1]:
            if q is p or q['score'] <= p['score']:
                continue
            cont, hr = geom(p['bbox'], q['bbox'])
            if best is None or cont > best[0]:
                best = (cont, hr, q['score'])
        ank = (p['kpts'][15][2], p['kpts'][16][2]) if len(p['kpts']) > 16 else (0, 0)
        cases.append({'t': round(f / 30.0, 2), 'score': round(p['score'], 3),
                      'cont': None if best is None else round(best[0], 3),
                      'hr': None if best is None else round(best[1], 3),
                      'ank': (round(ank[0], 2), round(ank[1], 2))})

print('共 %d 个躯干算不出的框' % len(cases))
print('时间  分数  包含度  高度比  两踝可信度')
for c in cases:
    print('%6.2f  %.2f  %s  %s  %s' % (c['t'], c['score'], c['cont'], c['hr'], c['ank']))

for cont_t in (0.85, 0.90, 0.95, 0.97):
    for hr_t in (0.55, 0.60, 0.70):
        for need_ank in (True, False):
            drop = []
            for c in cases:
                if c['cont'] is None:
                    continue
                if c['cont'] >= cont_t and c['hr'] <= hr_t:
                    if need_ank and not (c['ank'][0] < 0.2 or c['ank'][1] < 0.2):
                        continue
                    drop.append(c['t'])
            print('包含度>=%.2f 高度比<=%.2f 踝必须不可信=%s → 丢 %d 个：%s'
                  % (cont_t, hr_t, need_ank, len(drop), drop))
