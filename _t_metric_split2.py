# -*- coding: utf-8 -*-
"""接着 _t_metric_split.py：把两把尺子的组合扫全，并找出离群的那一对。"""
import json, itertools, statistics
D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
nF = min(len(rows), len(GT['frames']))
key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]

def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
def contain(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    return (it / min(area(a), area(b))) if it > 0 else 0.0

def feats(a, b):
    ka, kb = a['kpts'], b['kpts']
    Hpx = max((a['bbox'][3] - a['bbox'][1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    shared = [j for j in range(17) if ka[j][2] >= 0.4 and kb[j][2] >= 0.4]
    if len(shared) < 4 or Hpx <= 1:
        return None
    pa = [[ka[j][0] * 640, ka[j][1] * 360] for j in shared]
    pb = [[kb[j][0] * 640, kb[j][1] * 360] for j in shared]
    def mid(k, i, j):
        if k[i][2] >= 0.4 and k[j][2] >= 0.4:
            return [(k[i][0] + k[j][0]) / 2 * 640, (k[i][1] + k[j][1]) / 2 * 360]
        return None
    def tor(p):
        k = p['kpts']; sh = mid(k, 5, 6); hp = mid(k, 11, 12)
        if not (sh and hp): return None, None
        c = [(sh[0] + hp[0]) / 2, (sh[1] + hp[1]) / 2]
        L = ((sh[0] - hp[0]) ** 2 + (sh[1] - hp[1]) ** 2) ** 0.5
        return c, (L if L > 3 else None)
    ca, La = tor(a); cb, Lb = tor(b)
    if ca is None or cb is None or not La or not Lb:
        return None
    trans = (((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5) / Hpx
    ra = [[q[0] - ca[0], q[1] - ca[1]] for q in pa]
    rb = [[q[0] - cb[0], q[1] - cb[1]] for q in pb]
    sh1 = sum((((x[0] / La - y[0] / Lb) ** 2 + (x[1] / La - y[1] / Lb) ** 2) ** 0.5)
              for x, y in zip(ra, rb)) / len(ra)
    dev = sum(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x, y in zip(pa, pb)) / len(pa) / Hpx
    return dict(dev=dev, trans=trans, shape1=sh1, shared=len(shared))

same, diff = [], []
for f in range(nF):
    ds = rows[f][1]
    lab = [gts[f].get(key(p['bbox'])) if f < len(gts) else None for p in ds]
    for i, j in itertools.combinations(range(len(ds)), 2):
        if lab[i] is None or lab[j] is None or lab[i] < 0 or lab[j] < 0:
            continue
        if contain(ds[i]['bbox'], ds[j]['bbox']) < 0.85 and contain(ds[j]['bbox'], ds[i]['bbox']) < 0.85:
            continue
        ft = feats(ds[i], ds[j])
        if ft is None:
            continue
        ft.update(f=f, who=names[lab[i]] if lab[i] == lab[j] else (names[lab[i]] + '/' + names[lab[j]]),
                  s1=ds[i]['score'], s2=ds[j]['score'])
        (same if lab[i] == lab[j] else diff).append(ft)

print('样本：同人 %d / 异人 %d\n' % (len(same), len(diff)))
print('同人 31 对按「缩放+对齐后形状差」排序（离群的排前面）：')
for x in sorted(same, key=lambda z: -z['shape1'])[:8]:
    print('  %6.2fs %-4s 平移 %.3f  形状1 %.3f  旧dev %.3f  共点 %2d 分 %.2f/%.2f'
          % (x['f'] / 30, x['who'], x['trans'], x['shape1'], x['dev'], x['shared'], x['s1'], x['s2']))
print('\n异人 20 对按形状1排序（最像同人的排前面）：')
for x in sorted(diff, key=lambda z: z['shape1'])[:6]:
    print('  %6.2fs %-9s 平移 %.3f  形状1 %.3f  旧dev %.3f  共点 %2d 分 %.2f/%.2f'
          % (x['f'] / 30, x['who'], x['trans'], x['shape1'], x['dev'], x['shared'], x['s1'], x['s2']))

S = [x['shape1'] for x in same]; Dd = [x['shape1'] for x in diff]
print('\n形状1：同人最大 %.3f / 异人最小 %.3f' % (max(S), min(Dd)))
gap = (max(S) + min(Dd)) / 2
print('  中线 %.3f → 同人 %d/%d、异人 %d/%d\n'
      % (gap, sum(1 for v in S if v <= gap), len(S), sum(1 for v in Dd if v <= gap), len(Dd)))

print('再加一道「平移 ≤T1」的门（防止隔得远的相似骨架被并）：')
print('  T1      形状1≤%.2f 时 同人 / 异人' % gap)
for T1 in (0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30):
    tp = sum(1 for x in same if x['trans'] <= T1 and x['shape1'] <= gap)
    fp = sum(1 for x in diff if x['trans'] <= T1 and x['shape1'] <= gap)
    print('  %.2f       %2d/%2d        %d/%d' % (T1, tp, len(same), fp, len(diff)))

print('\n跟旧判据对比：')
for nm, fn in (('旧：平均位置差 ≤0.06', lambda x: x['dev'] <= 0.06),
               ('新：形状1 ≤%.2f' % gap, lambda x: x['shape1'] <= gap),
               ('新：形状1 ≤%.2f 且 平移 ≤0.10' % gap, lambda x: x['shape1'] <= gap and x['trans'] <= 0.10),
               ('新：形状1 ≤%.2f 且 平移 ≤0.20' % gap, lambda x: x['shape1'] <= gap and x['trans'] <= 0.20)):
    print('  %-30s 同人 %2d/%2d  异人 %d/%d'
          % (nm, sum(1 for x in same if fn(x)), len(same), sum(1 for x in diff if fn(x)), len(diff)))
