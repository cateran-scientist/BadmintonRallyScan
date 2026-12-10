# -*- coding: utf-8 -*-
"""回答用户四个数据问题：2964 帧的碎片框、57.64~58.09 秒张华为什么新开号、退回的 3 帧、号 5 去哪了。"""
import json

T = json.load(open('sig/pose_tracks_ylp640_256.json', encoding='utf-8'))
G = json.load(open('_t_gt.json', encoding='utf-8'))
L = json.load(open('labels/identity_labels_ylp640_256.json', encoding='utf-8'))['data']
names = L['names']
asg = {int(k): v for k, v in L['assign'].items()}
key = lambda b: ','.join('%.6f' % x for x in b)


def ts(f):
    cs = int(round(f / 30 * 100))
    return '%d:%02d.%02d' % (cs // 6000, (cs % 6000) // 100, cs % 100)


rows = {int(round(r['t'] * 30)): r for r in T['rows']}

print('=== A. 2964 帧（98.80 秒）这一帧')
for det in rows[2964]['dets']:
    print('  号 %-3d 框 %s 分 %.2f' % (det['id'], [round(v, 3) for v in det['bbox']], det['score']))
for f in (2960, 2964):
    gm = {key(d['bbox']): d['who'] for d in G['frames'][f]}
    print('  帧 %d 标注归属：' % f)
    for det in rows[f]['dets']:
        w = gm.get(key(det['bbox']))
        print('     号 %-3d 框 %s 标注=%s' % (det['id'], [round(v, 3) for v in det['bbox']],
                                          names[w] if w is not None and w >= 0 else w))

print()
print('=== B. 57.5~58.3 秒（帧 1725~1749）每帧的框与号')
for f in range(1725, 1750):
    if f not in rows:
        continue
    gm = {key(d['bbox']): d['who'] for d in G['frames'][f]}
    parts = []
    for det in rows[f]['dets']:
        w = gm.get(key(det['bbox']))
        parts.append('#%d=%s(%.2f)' % (det['id'], names[w] if w is not None and w >= 0 else ('未归' if w == -1 else '?'), det['score']))
    print('  %s 帧%-5d %s' % (ts(f), f, '  '.join(parts)))

print()
print('=== C. 退回的 3 帧')
for f in (796, 797, 798, 799, 800, 801, 802):
    if f not in rows:
        continue
    gm = {key(d['bbox']): d['who'] for d in G['frames'][f]}
    parts = []
    for det in rows[f]['dets']:
        w = gm.get(key(det['bbox']))
        parts.append('#%d=%s' % (det['id'], names[w] if w is not None and w >= 0 else ('未归' if w == -1 else '?')))
    print('  %s 帧%-5d %s' % (ts(f), f, '  '.join(parts)))

print()
print('=== D. 每个号覆盖的时间段与标注主体')
for i, segs in sorted(asg.items()):
    cnt = {}
    for s in segs:
        cnt[s['who']] = cnt.get(s['who'], 0) + s['f1'] - s['f0'] + 1
    main = max(cnt, key=cnt.get)
    f0 = min(s['f0'] for s in segs)
    f1 = max(s['f1'] for s in segs)
    print('  号 %-3d %s ~ %s  主体=%s  %d 帧  段数 %d'
          % (i, ts(f0), ts(f1), names[main] if main >= 0 else '未归人', sum(cnt.values()), len(segs)))
