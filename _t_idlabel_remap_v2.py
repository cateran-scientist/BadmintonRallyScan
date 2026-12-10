# -*- coding: utf-8 -*-
"""人标迁移：追踪号整体重编号后，把 labels/identity_labels_<变体>.json 的归属
按「帧 + 框坐标」搬到新号上（号变了，人和框没变）。

输入：旧轨迹备份（sig/pose_tracks_ylp640_256.json.bak_20261209）
      新轨迹（sig/pose_tracks_ylp640_256.json）
      labels/identity_labels_ylp640_256.json
输出：改写 labels 活文件（先备份），data.assign 变成「新号 → 段」；
      逐帧打印每个人在新编号下的段，方便肉眼核对。

用法：python _t_idlabel_remap_v2.py [--write]
"""
import json, sys, time
from collections import Counter, defaultdict

VAR = 'ylp640_256'
OLD_F = 'sig/pose_tracks_%s.json.bak_20261209' % VAR
NEW_F = 'sig/pose_tracks_%s.json' % VAR
LAB = 'labels/identity_labels_%s.json' % VAR
FPS = 30
WRITE = '--write' in sys.argv

key = lambda b: ','.join('%.6f' % x for x in b)
OLD = json.load(open(OLD_F, encoding='utf-8'))
NEW = json.load(open(NEW_F, encoding='utf-8'))
L = json.load(open(LAB, encoding='utf-8'))
data = L['data'] if 'data' in L else L
names = data['names']
assign = {int(k): v for k, v in data['assign'].items()}

old = {}
for r in OLD['rows']:
    old[int(round(r['t'] * FPS))] = {key(d['bbox']): d['id'] for d in r['dets']}
new = {}
for r in NEW['rows']:
    new[int(round(r['t'] * FPS))] = {key(d['bbox']): d['id'] for d in r['dets']}

who_at = defaultdict(dict)
for oid, segs in assign.items():
    for s in segs:
        for f in range(s['f0'], s['f1'] + 1):
            who_at[f][oid] = s['who']

votes = defaultdict(lambda: defaultdict(Counter))
n_map = n_lost = 0
for f, m in old.items():
    nm = new.get(f, {})
    for k, oid in m.items():
        w = who_at.get(f, {}).get(oid)
        if w is None:
            continue
        if k in nm:
            votes[nm[k]][f][w] += 1
            n_map += 1
        else:
            n_lost += 1

out = {}
for nid, fr in votes.items():
    per = {}
    for f, c in fr.items():
        per[f] = c.most_common(1)[0][0]
    fs = sorted(per)
    segs = []
    for f in fs:
        w = per[f]
        if segs and segs[-1]['who'] == w and f == segs[-1]['f1'] + 1:
            segs[-1]['f1'] = f
        else:
            segs.append({'f0': f, 'f1': f, 'who': w})
    out[nid] = segs

print('按「帧+框」迁移：成功 %d 个「检测-帧」，原号对应的框已被去掉 %d 个' % (n_map, n_lost))
print('新号 %d 个，原号 %d 个' % (len(out), len(assign)))
conf = 0
for nid in sorted(out):
    segs = out[nid]
    mixed = len({s['who'] for s in segs})
    if mixed > 1:
        conf += 1
    txt = '  '.join('%s %d~%d' % (names[s['who']], s['f0'], s['f1']) for s in segs)
    print('  #%-3d %s%s' % (nid, txt, '   ← 这个人身上出现多个名字' if mixed > 1 else ''))
print('一个号身上出现多个名字的：%d 个（应尽量为 0；有就是旧标本来就串了）' % conf)

# 旧号里哪些彻底没了
lost_ids = [i for i in assign if i not in out]
print('旧号里没有对应新号的：%s' % (lost_ids or '无'))

if WRITE:
    bak = LAB + '.bak_' + time.strftime('%Y%m%d_%H%M%S')
    import shutil
    shutil.copyfile(LAB, bak)
    data['assign'] = {str(k): v for k, v in sorted(out.items())}
    data['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    json.dump(L, open(LAB, 'w', encoding='utf-8'), ensure_ascii=False)
    print('已写入 %s（备份 %s）' % (LAB, bak))
else:
    print('（只算不写；加 --write 才落盘）')
