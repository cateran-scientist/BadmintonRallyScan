# -*- coding: utf-8 -*-
"""只读核查：只读项目文件（45 号版）里 号12 / 号38 / 号40 / 号26 的完整分段。"""
import json
import os

P = r'P:\guoxi\SynologyDrive\Desktop\badminton\annot_人物标记_只读项目文件.tnproj.json'
j = json.load(open(P, encoding='utf-8'))
v = j['idlabel']['variants']['ylp640_256']['data']
a, names = v['assign'], v['names']

print('文件：', P)
print('idlabel.saved =', j['idlabel'].get('saved'), ' updated =', j.get('updated'))
print('names =', names)
print('号%d 段%d 帧%d'
      % (len(a), sum(len(x) for x in a.values()),
         sum(int(s['f1']) - int(s['f0']) + 1 for x in a.values() for s in x)))
print()


def nm(w):
    return '未归人(who=-1)' if int(w) < 0 else names[int(w)]


def tc(f):
    return '%d:%05.2f' % (f // 30, f % 30 / 30.0)


for tid in ('12', '38', '40', '26'):
    segs = a.get(tid, [])
    print('=== 号 %s：共 %d 段，合计 %d 帧 ==='
          % (tid, len(segs), sum(int(s['f1']) - int(s['f0']) + 1 for s in segs)))
    for s in segs:
        f0, f1 = int(s['f0']), int(s['f1'])
        print('   帧 %5d~%-5d (%s~%s)  %4d 帧  %s'
              % (f0, f1, tc(f0), tc(f1), f1 - f0 + 1, nm(s['who'])))
    print()

print('=== 全文所有「未归人」段 ===')
u = sorted((int(t), int(s['f0']), int(s['f1']))
           for t, segs in a.items() for s in segs if int(s['who']) < 0)
for t, f0, f1 in u:
    print('   号%-3d 帧 %d~%d (%s)  %d 帧' % (t, f0, f1, tc(f0), f1 - f0 + 1))
print('   合计 %d 条' % len(u))
print()

print('=== 各人总帧数 ===')
tot = {}
for t, segs in a.items():
    for s in segs:
        k = nm(s['who'])
        tot[k] = tot.get(k, 0) + int(s['f1']) - int(s['f0']) + 1
for k in sorted(tot, key=lambda x: -tot[x]):
    print('   %-14s %6d 帧' % (k, tot[k]))
