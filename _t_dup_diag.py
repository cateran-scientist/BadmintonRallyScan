# -*- coding: utf-8 -*-
"""把「同一个人同一帧有两个框」的每一对摊开：
   谁给的框（第一步还是第二步）、交并比、包含度、骨架一致率、分数。
   并算出「骨架重合度去重」会砍掉哪些框、其中哪些是某人这一帧唯一的框。
   只读，不改任何生产文件。"""
import json, itertools

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
names = GT['names']
nF = min(len(rows), len(GT['frames']))

key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]

W_PX, H_PX = 640.0, 360.0


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def iou_cont(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0, 0.0
    ua = area(a) + area(b) - inter
    mn = min(area(a), area(b))
    return (inter / ua if ua > 0 else 0.0), (inter / mn if mn > 0 else 0.0)


def skel(a, b):
    ka, kb = a.get('kpts'), b.get('kpts')
    if not ka or not kb or len(ka) < 17 or len(kb) < 17:
        return -1, -1
    H = max((a['bbox'][3] - a['bbox'][1]) * H_PX, (b['bbox'][3] - b['bbox'][1]) * H_PX)
    sh = ok = 0
    for j in range(17):
        if not (ka[j][2] >= 0.4) or not (kb[j][2] >= 0.4):
            continue
        sh += 1
        d = (((ka[j][0] - kb[j][0]) * W_PX) ** 2 + ((ka[j][1] - kb[j][1]) * H_PX) ** 2) ** 0.5
        if d <= 0.05 * H:
            ok += 1
    if sh < 4:
        return -1, -1
    return sh, ok / sh


same_pairs, diff_pairs = [], []

for f in range(nF):
    ds = rows[f][1]
    lab = [(gts[f].get(key(p['bbox'])) if f < len(gts) else None) for p in ds]
    for i, j in itertools.combinations(range(len(ds)), 2):
        wi, wj = lab[i], lab[j]
        if wi is None or wj is None or wi < 0 or wj < 0:
            continue
        iou, cont = iou_cont(ds[i]['bbox'], ds[j]['bbox'])
        sh, ag = skel(ds[i], ds[j])
        rec = dict(f=f, wi=wi, wj=wj, i=i, j=j, iou=round(iou, 3), cont=round(cont, 3),
                   shared=sh, agree=(round(ag, 3) if ag >= 0 else -1),
                   s_i=ds[i]['score'], s_j=ds[j]['score'],
                   src_i=ds[i].get('src'), src_j=ds[j].get('src'),
                   h_i=round((ds[i]['bbox'][3] - ds[i]['bbox'][1]) * H_PX, 1),
                   h_j=round((ds[j]['bbox'][3] - ds[j]['bbox'][1]) * H_PX, 1),
                   top_i=round(ds[i]['bbox'][1] * H_PX, 1),
                   top_j=round(ds[j]['bbox'][1] * H_PX, 1))
        if wi == wj:
            same_pairs.append(rec)
        elif ag >= 0.70:
            diff_pairs.append(rec)

# ---------- 模拟「骨架重合度 0.70」去重 ----------
SKEL_T = 0.70
killed_recs = []     # 被砍的框（含：砍它的是谁、砍完这人还有没有框）
n_killed = 0
for f in range(nF):
    ds = rows[f][1]
    order = sorted(range(len(ds)), key=lambda k: -(ds[k]['score'] or 0))
    keep, kill = [], []
    for k in order:
        killer = None
        for q in keep:
            _, ag = skel(ds[k], ds[q])
            if ag >= SKEL_T:
                killer = q
                break
        if killer is None:
            keep.append(k)
        else:
            kill.append((k, killer))

    def who_of(k):
        w = gts[f].get(key(ds[k]['bbox'])) if f < len(gts) else None
        return None if w is None else w

    n_killed += len(kill)
    for k, q in kill:
        w = who_of(k)
        if w is None:
            continue
        left = sum(1 for x in keep if who_of(x) == w)
        killed_recs.append(dict(f=f, k=k, q=q, who=w if w >= 0 else None,
                                left=left, score=ds[k]['score'], keep_score=ds[q]['score'],
                                agree=round(skel(ds[k], ds[q])[1], 3),
                                h_k=round((ds[k]['bbox'][3] - ds[k]['bbox'][1]) * H_PX, 1),
                                h_q=round((ds[q]['bbox'][3] - ds[q]['bbox'][1]) * H_PX, 1)))

print('同人双框对数：%d   不同人但骨架≥0.70 的对数：%d   骨架去重砍掉的框：%d'
      % (len(same_pairs), len(diff_pairs), n_killed))
print('  其中砍完这人这一帧一个框都不剩：%d 个人-帧'
      % sum(1 for r in killed_recs if r['who'] is not None and r['left'] == 0))

print('\n=== 同一个人同一帧两个框（%d 对）===' % len(same_pairs))
print(' 帧    时间     谁      交并比 包含度 骨架一致 分数      框高      上边缘   第几步的框')
for r in sorted(same_pairs, key=lambda z: z['f']):
    print('%5d %7.2fs %-5s %.3f %.3f  %-5s %.2f/%.2f %5.1f/%5.1f %5.1f/%5.1f  src %s/%s' % (
        r['f'], r['f'] / 30, names[r['wi']], r['iou'], r['cont'],
        ('%.2f' % r['agree']) if r['agree'] >= 0 else 'n/a',
        r['s_i'], r['s_j'], r['h_i'], r['h_j'], r['top_i'], r['top_j'], r['src_i'], r['src_j']))

print('\n=== 不同人、骨架一致率 ≥0.70（去重会误杀）===')
for r in sorted(diff_pairs, key=lambda z: z['f']):
    print('%5d %7.2fs %-5s(%.2f) / %-5s(%.2f)  骨架 %.2f 共点 %2d 包含度 %.2f 交并比 %.3f 框高 %.0f/%.0f'
          % (r['f'], r['f'] / 30, names[r['wi']], r['s_i'], names[r['wj']], r['s_j'],
             r['agree'], r['shared'], r['cont'], r['iou'], r['h_i'], r['h_j']))

print('\n=== 骨架去重砍完之后「这人这帧没框」的 %d 例 ==='
      % sum(1 for r in killed_recs if r['who'] is not None and r['left'] == 0))
for r in killed_recs:
    if r['who'] is None or r['left'] > 0:
        continue
    print('%5d %7.2fs %-5s 砍掉分数 %.2f 框高 %.0f（留下的那个分数 %.2f 框高 %.0f 骨架 %.2f）'
          % (r['f'], r['f'] / 30, names[r['who']], r['score'], r['h_k'],
             r['keep_score'], r['h_q'], r['agree']))

json.dump(dict(same=same_pairs, diff=diff_pairs, killed=killed_recs),
          open('_t_dup_diag.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('\n写出 _t_dup_diag.json')
