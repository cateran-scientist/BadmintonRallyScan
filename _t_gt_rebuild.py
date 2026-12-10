# -*- coding: utf-8 -*-
"""按最新人标重建「检测级真值」：每个检测框 → 谁。
   来源：sig/pose_tracks_ylp640_256.json（逐帧检测 + 追踪号）
        人标的 assign（号 + 帧段 → 谁）
        pose_exp_results.json（同一版检测，用作框的顺序基准）
   产物：_t_gt.json（frames[f] = [{bbox, who}]，顺序与 pose_exp_results 一致）
"""
import json

FPS = 30.0
T = json.load(open('sig/pose_tracks_ylp640_256.json', encoding='utf-8'))
D = json.load(open('pose_exp_results.json', encoding='utf-8'))
L = json.load(open('labels/identity_labels_ylp640_256.json', encoding='utf-8'))
data = L.get('data') or L
names = data['names']
assign = {int(k): v for k, v in data['assign'].items()}

key = lambda b: ','.join('%.6f' % x for x in b)

# 帧号 → {框坐标: who}
tracks = {}
for r in T['rows']:
    f = int(round(r['t'] * FPS))
    m = {}
    for d in r['dets']:
        who = None
        for s in assign.get(d['id'], ()):
            if s['f0'] <= f <= s['f1']:
                who = s['who']
                break
        m[key(d['bbox'])] = who
    tracks[f] = m

rows = D['people']['ylp640_256']
frames = []
miss = 0
tot = 0
for f, r in enumerate(rows):
    m = tracks.get(f, {})
    out = []
    for p in r[1]:
        tot += 1
        k = key(p['bbox'])
        if k in m:
            out.append({'bbox': p['bbox'], 'who': m[k]})
        else:
            miss += 1
            out.append({'bbox': p['bbox'], 'who': None})
    frames.append(out)

lab = sum(1 for L2 in frames for d in L2 if d['who'] is not None)
known = sum(1 for L2 in frames for d in L2 if d['who'] is not None and d['who'] >= 0)
print('检测 %d 个，真值覆盖 %d（%.2f%%），其中 who>=0 %d，未匹配 %d'
      % (tot, lab, 100.0 * lab / tot, known, miss))

# 与旧真值比，看用户这次改了哪些
try:
    OLD = json.load(open('_t_gt_prev.json', encoding='utf-8'))
    chg = 0
    for f, (a, b) in enumerate(zip(OLD['frames'], frames)):
        ma = {key(d['bbox']): d['who'] for d in a}
        for d in b:
            w0 = ma.get(key(d['bbox']))
            if w0 != d['who']:
                chg += 1
    print('与上一版真值相比，归属变了的检测：%d 个' % chg)
except FileNotFoundError:
    print('（没有 _t_gt_prev.json，跳过对比）')

json.dump({'names': names, 'frames': frames}, open('_t_gt.json', 'w', encoding='utf-8'),
          ensure_ascii=False)
print('写出 _t_gt.json')
