# -*- coding: utf-8 -*-
"""只读统计：① 同帧框对的重合度分布（分同人/异人）；② 躯干算不出的框到底被谁包住。
用于回答「更保守的去重门槛该定多少」「两人框重合有多频繁」。"""
import json
from collections import Counter

W, H = 640, 360
D = json.load(open('P:/tracknet/pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
rows = D['people']['ylp640_256']
key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]
names = GT['names']


def torso(p):
    k = p.get('kpts')
    if not k or len(k) < 17:
        return None
    if any(k[i][2] < 0.4 for i in (5, 6, 11, 12)):
        return None
    sh = ((k[5][0] + k[6][0]) / 2 * W, (k[5][1] + k[6][1]) / 2 * H)
    hp = ((k[11][0] + k[12][0]) / 2 * W, (k[11][1] + k[12][1]) / 2 * H)
    L = ((sh[0] - hp[0]) ** 2 + (sh[1] - hp[1]) ** 2) ** 0.5
    return L if L > 3 else None


def pair_geom(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * W
    iy = max(0.0, min(ay2, by2) - max(ay1, by1)) * H
    inter = ix * iy
    aa = (ax2 - ax1) * W * (ay2 - ay1) * H
    ab = (bx2 - bx1) * W * (by2 - by1) * H
    iou = inter / (aa + ab - inter) if (aa + ab - inter) > 0 else 0.0
    cont = inter / min(aa, ab) if min(aa, ab) > 0 else 0.0
    hr = (a[3] - a[1]) / (b[3] - b[1]) if (b[3] - b[1]) > 0 else 0.0
    return iou, cont, hr


n_frame = 0
n_det = 0
# 框对统计：<(类别, 指标)> -> 计数
buckets = {'same': Counter(), 'diff': Counter()}
pair_list = []
nt = []
for f, r in enumerate(rows):
    dets = r[1]
    n_frame += 1
    n_det += len(dets)
    who = gts[f] if f < len(gts) else {}
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            a, b = dets[i], dets[j]
            iou, cont, hr = pair_geom(a['bbox'], b['bbox'])
            wa = who.get(key(a['bbox']))
            wb = who.get(key(b['bbox']))
            cls = 'same' if (wa is not None and wa >= 0 and wa == wb) else 'diff'
            if wa is None or wb is None or wa < 0 or wb < 0:
                cls = 'unk'
            if cls in buckets:
                buckets[cls]['iou>=0.2'] += iou >= 0.2
                buckets[cls]['iou>=0.3'] += iou >= 0.3
                buckets[cls]['iou>=0.5'] += iou >= 0.5
                buckets[cls]['cont>=0.85'] += cont >= 0.85
                buckets[cls]['cont>=0.95'] += cont >= 0.95
                buckets[cls]['n'] += 1
            if iou >= 0.2:
                pair_list.append((f / 30.0, cls, round(iou, 3), round(cont, 3),
                                  round(hr, 2), names[wa] if wa is not None and wa >= 0 else '?',
                                  names[wb] if wb is not None and wb >= 0 else '?'))
    # 躯干算不出的框
    for p in dets:
        if torso(p) is not None:
            continue
        ba = p['bbox']
        best = None
        for q in dets:
            if q is p:
                continue
            iou, cont, hr = pair_geom(ba, q['bbox'])
            if best is None or cont > best[1]:
                best = (q, cont, hr, iou)
        wa = who.get(key(ba))
        wq = who.get(key(best[0]['bbox'])) if best else None
        nt.append((f / 30.0, round(p['score'], 3), round((ba[3] - ba[1]) * H, 1),
                   None if best is None else round(best[1], 3),
                   None if best is None else round(best[2], 3),
                   None if best is None else round(best[3], 3),
                   names[wa] if wa is not None and wa >= 0 else ('未标' if wa is None else '未归人'),
                   names[wq] if wq is not None and wq >= 0 else ('未标' if wq is None else '未归人'),
                   None if best is None else round(best[0]['score'], 3)))

print('帧数 %d  框数 %d  平均 %.2f' % (n_frame, n_det, n_det / max(1, n_frame)))
for cls in ('same', 'diff'):
    c = buckets[cls]
    n = max(1, c['n'])
    print('%s 对 %d 对：IoU>=0.2 %d(%.1f%%)  IoU>=0.3 %d(%.1f%%)  IoU>=0.5 %d  包含度>=0.85 %d  包含度>=0.95 %d'
          % (cls, c['n'], c['iou>=0.2'], 100.0 * c['iou>=0.2'] / n, c['iou>=0.3'],
             100.0 * c['iou>=0.3'] / n, c['iou>=0.5'], c['cont>=0.85'], c['cont>=0.95']))

print('\n=== 躯干算不出的框：共 %d 个 ===' % len(nt))
print('时间  分数  框高px  最佳包含度  高度比  IoU  本人标注  包住它的框标注  它的分数')
for t in nt:
    print('%.2f  %.2f  %5.1f   %s  %s  %s  %s  %s  %s' % (
        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]))

print('\n=== IoU>=0.2 的异人框对（可能是「两人框重合」）===')
diff = [p for p in pair_list if p[1] == 'diff']
print('共 %d 对，涉及 %d 帧' % (len(diff), len(set(p[0] for p in diff))))
for p in diff[:40]:
    print('  %.2fs iou=%.3f cont=%.3f 高度比=%.2f  %s / %s' % (p[0], p[2], p[3], p[4], p[5], p[6]))
print('\n=== IoU>=0.2 的同人框对（去重目标）===')
same = [p for p in pair_list if p[1] == 'same']
print('共 %d 对' % len(same))
for p in same[:20]:
    print('  %.2fs iou=%.3f cont=%.3f 高度比=%.2f  %s / %s' % (p[0], p[2], p[3], p[4], p[5], p[6]))
