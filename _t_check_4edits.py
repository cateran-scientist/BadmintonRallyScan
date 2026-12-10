# -*- coding: utf-8 -*-
"""只读核查：用户四处改标在 45 号版 / 30 号版里的现状。"""
import json
import os

BASE = r'P:\guoxi\SynologyDrive\Desktop\badminton'
P_RO = os.path.join(BASE, 'annot_人物标记_只读项目文件.tnproj.json')
P_AN = os.path.join(BASE, 'annot.tnproj.json')
T45 = os.path.join(BASE, 'annot_人物标记_只读项目文件.tnproj', 'pose',
                   'pose_tracks_va031819a_ylp640_256.json')
T30 = os.path.join(BASE, 'annot.tnproj', 'pose',
                   'pose_tracks_va031819a_ylp640_256.json')


def idl(p):
    j = json.load(open(p, encoding='utf-8'))
    v = j['idlabel']['variants']['ylp640_256']['data']
    return v['assign'], v['names'], j['idlabel'].get('saved'), j.get('updated')


def tr(p):
    j = json.load(open(p, encoding='utf-8'))
    out = {}
    for fi, r in enumerate(j.get('rows') or []):
        for d in (r.get('dets') or []):
            out.setdefault(fi, []).append(d)
    return out


def who(a, n, tid, f):
    for s in a.get(str(tid), []):
        if int(s['f0']) <= f <= int(s['f1']):
            return '未归人' if int(s['who']) < 0 else n[int(s['who'])]
    return '(无段)'


a45, n45, s45, u45 = idl(P_RO)
a30, n30, s30, u30 = idl(P_AN)
t30 = tr(T30)
t45 = tr(T45) if os.path.exists(T45) else {}

print('只读(45号): 号%d 段%d 帧%d  saved=%s updated=%s'
      % (len(a45), sum(len(x) for x in a45.values()),
         sum(int(s['f1']) - int(s['f0']) + 1 for x in a45.values() for s in x), s45, u45))
print('annot(30号): 号%d 段%d 帧%d  saved=%s updated=%s'
      % (len(a30), sum(len(x) for x in a30.values()),
         sum(int(s['f1']) - int(s['f0']) + 1 for x in a30.values() for s in x), s30, u30))
print()

print('=== 四处改动逐帧核对 ===')
cases = [(12, [797, 798, 801], '号12 三帧踢回未归人'),
         (38, [4928, 4929, 4958, 4964], '号38 cici->张鹏宇'),
         (40, [4960, 4961, 4962], '号40 cici->张鹏宇'),
         (26, [2964], '号26 帧2964 踢回')]
for tid, frs, label in cases:
    print(' %s' % label)
    for f in frs:
        s30txt = ' '.join('#%d:%s' % (d['id'], who(a30, n30, d['id'], f))
                          for d in sorted(t30.get(f, []), key=lambda x: int(x['id'])))
        s45txt = ' '.join('#%d:%s' % (d['id'], who(a45, n45, d['id'], f))
                          for d in sorted(t45.get(f, []), key=lambda x: int(x['id'])))
        print('   帧%d (%.2f s)  45号版[%s]  30号版[%s]'
              % (f, f / 30.0, s45txt or '无', s30txt or '无'))
    print()

print('=== 两版未归人段全列 ===')
for nm, (a, n) in [('45号', (a45, n45)), ('30号', (a30, n30))]:
    u = sorted((int(t), int(s['f0']), int(s['f1']))
               for t, segs in a.items() for s in segs if int(s['who']) < 0)
    print(' %s 共 %d 条' % (nm, len(u)))
    for t, f0, f1 in u:
        print('    号%-3d 帧 %d~%d  %.2f s' % (t, f0, f1, f0 / 30.0))
