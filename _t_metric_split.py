# -*- coding: utf-8 -*-
"""「平均位置差」该不该拆成「整体平移」+「对齐后的形状差」？

用户的质疑：两个骨架形状完全一样、只是整体平移 x，与每个点随机偏 x，平均位置差都是 x，
但前者显然更一致。所以要拆。拆完的问题是：会不会把「隔得较远的两个相似骨架」判成同一个人？
这里用同人 31 对 / 异人 20 对实测。

口径：
  Hpx      框高（像素），所有量都除以它
  躯干中心  肩中点(5,6) 与髋中点(11,12) 的中点；缺就退化成「可信关节的质心」
  躯干长度  肩中点与髋中点的距离（用来做尺度归一）
  trans      两个躯干中心的距离 ÷ Hpx            ← 「整体平移了多少」
  shape0     各自减去自己的躯干中心后，逐点平均距离 ÷ Hpx   ← 「形状差多少」（不管平移）
  shape1     再各自除以自己的躯干长度                    ← 「形状差多少」（不管平移和大小）
  dev(旧)    不减去中心，直接逐点平均距离 ÷ Hpx
"""
import json, itertools, statistics
D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
nF = min(len(rows), len(GT['frames']))
key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]


def area(b): return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def contain(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    return (it / min(area(a), area(b))) if it > 0 else 0.0


def torso(p, Hpx, shared_idx):
    k = p['kpts']
    def mid(i, j):
        if k[i][2] >= 0.4 and k[j][2] >= 0.4:
            return [(k[i][0] + k[j][0]) / 2 * 640, (k[i][1] + k[j][1]) / 2 * 360]
        return None
    sh = mid(5, 6)
    hp = mid(11, 12)
    if sh and hp:
        c = [(sh[0] + hp[0]) / 2, (sh[1] + hp[1]) / 2]
        L = (((sh[0] - hp[0]) ** 2 + (sh[1] - hp[1]) ** 2) ** 0.5)
        return c, (L if L > 3 else None)
    pts = [[k[j][0] * 640, k[j][1] * 360] for j in shared_idx]
    if not pts:
        return None, None
    c = [sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)]
    return c, None


def pair_feats(a, b):
    ka, kb = a['kpts'], b['kpts']
    Hpx = max((a['bbox'][3] - a['bbox'][1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    shared = [j for j in range(17) if ka[j][2] >= 0.4 and kb[j][2] >= 0.4]
    if len(shared) < 4 or Hpx <= 1:
        return None
    pa = [[ka[j][0] * 640, ka[j][1] * 360] for j in shared]
    pb = [[kb[j][0] * 640, kb[j][1] * 360] for j in shared]
    dev = sum(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x, y in zip(pa, pb)) / len(pa) / Hpx
    ca, La = torso(a, Hpx, shared)
    cb, Lb = torso(b, Hpx, shared)
    if ca is None or cb is None:
        return None
    trans = (((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5) / Hpx
    # 各自以躯干中心为原点
    ra = [[q[0] - ca[0], q[1] - ca[1]] for q in pa]
    rb = [[q[0] - cb[0], q[1] - cb[1]] for q in pb]
    s0 = sum(((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2) ** 0.5 for x, y in zip(ra, rb)) / len(ra) / Hpx
    if La and Lb:
        s1 = sum((((x[0] / La - y[0] / Lb) ** 2 + (x[1] / La - y[1] / Lb) ** 2) ** 0.5)
                 for x, y in zip(ra, rb)) / len(ra)
    else:
        s1 = None
    return dict(dev=dev, trans=trans, shape0=s0, shape1=s1,
                shared=len(shared), Hpx=Hpx, La=La, Lb=Lb)


same, diff = [], []
for f in range(nF):
    ds = rows[f][1]
    lab = [gts[f].get(key(p['bbox'])) if f < len(gts) else None for p in ds]
    for i, j in itertools.combinations(range(len(ds)), 2):
        if lab[i] is None or lab[j] is None or lab[i] < 0 or lab[j] < 0:
            continue
        if contain(ds[i]['bbox'], ds[j]['bbox']) < 0.85 and contain(ds[j]['bbox'], ds[i]['bbox']) < 0.85:
            continue
        ft = pair_feats(ds[i], ds[j])
        if ft is None:
            continue
        ft['f'] = f
        (same if lab[i] == lab[j] else diff).append(ft)

print('样本：同人 %d 对 / 异人 %d 对（含包含度 ≥0.85，任一方向）\n' % (len(same), len(diff)))


def rng(tag, arr, k):
    v = sorted(x[k] for x in arr if x[k] is not None)
    if not v:
        print('  %-8s 无数据' % tag); return
    print('  %-8s 中位 %.3f  最小 %.3f  最大 %.3f' % (tag, statistics.median(v), v[0], v[-1]))


for k, nm in (('dev', '旧「平均位置差」'), ('trans', '整体平移'), ('shape0', '对齐后形状差'), ('shape1', '缩放+对齐后形状差')):
    print('【%s】' % nm)
    rng('同人', same, k); rng('异人', diff, k)
    print()

print('单尺子能切到什么程度（要求同人全抓 / 异人零误判）：')
for k, nm in (('dev', '旧平均位置差'), ('trans', '平移'), ('shape0', '形状0'), ('shape1', '形状1')):
    S = [x[k] for x in same if x[k] is not None]
    Dd = [x[k] for x in diff if x[k] is not None]
    if not S or not Dd:
        continue
    gap_ok = max(S) < min(Dd)
    print('  %-10s 同人最大 %.3f  异人最小 %.3f  %s'
          % (nm, max(S), min(Dd), '★ 能完全切开' if gap_ok else '切不开'))

print('\n两把尺子组合（平移 ≤T1 且 形状 ≤T2）：')
for k in ('shape0', 'shape1'):
    S = [x for x in same if x[k] is not None]
    Dd = [x for x in diff if x[k] is not None]
    print('  用 %s：' % k)
    for T1 in (0.10, 0.15, 0.20, 0.25, 0.30):
        for T2 in (0.02, 0.03, 0.04, 0.05, 0.06):
            tp = sum(1 for x in S if x['trans'] <= T1 and x[k] <= T2)
            fp = sum(1 for x in Dd if x['trans'] <= T1 and x[k] <= T2)
            if tp == len(S) and fp == 0:
                print('    T1=%.2f T2=%.2f → 同人 %d/%d、异人 %d/%d ★' % (T1, T2, tp, len(S), fp, len(Dd)))
    # 也给出最接近的几组
    print('    （全部组合里最好的）')
