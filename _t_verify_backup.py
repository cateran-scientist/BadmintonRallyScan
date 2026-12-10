# -*- coding: utf-8 -*-
"""核查桌面「人物标记」备份是否可靠，重点是 45 号缩略图那 2,380 张重合帧。"""
import hashlib
import json
import os

ROOT = r'P:\tracknet'
SIG = os.path.join(ROOT, 'sig')
BK = r'P:\guoxi\SynologyDrive\Desktop\人物标记'


def load_track(p):
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    m = {}
    for i, r in enumerate(j.get('rows') or []):
        for d in (r.get('dets') or []):
            m[(int(d.get('id')), i)] = d
    return m, j


t45, j45 = load_track(os.path.join(SIG, 'pose_tracks_ylp640_256.json.bak_20261209'))
t30, j30 = load_track(os.path.join(SIG, 'pose_tracks_ylp640_256.json'))
common = set(t45) & set(t30)
print('45 号框=%d  30 号框=%d  重合(号,帧)=%d' % (len(t45), len(t30), len(common)))

maxd = 0.0
worst = None
same = 0
diff = 0
for k in common:
    a, b = t45[k].get('bbox') or [], t30[k].get('bbox') or []
    if len(a) != len(b):
        diff += 1
        continue
    d = max(abs(float(x) - float(y)) for x, y in zip(a, b)) if a else 0.0
    if d <= 1e-9:
        same += 1
    else:
        diff += 1
        if d > maxd:
            maxd, worst = d, k
print('  bbox 完全相同=%d  不同=%d  最大差=%s  最差处=%s' % (same, diff, maxd, worst))
if worst:
    print('     45 号 bbox=%s' % t45[worst].get('bbox'))
    print('     30 号 bbox=%s' % t30[worst].get('bbox'))

# 45 号索引核查
ip = os.path.join(BK, '缩略图', '45号索引_index.json')
if os.path.isfile(ip):
    with open(ip, encoding='utf-8') as f:
        ix = json.load(f)
    idx = set()
    for k, fs in (ix.get('tracks') or {}).items():
        for f in fs:
            idx.add((int(k), int(f)))
    d = os.path.join(BK, '缩略图', 'idlabel_ylp640_256')
    files = set(x for x in os.listdir(d) if x.lower().endswith('.jpg'))
    miss = [k for k in idx if '%d_%d.jpg' % (k[1], k[0]) not in files]
    print('\n45 号索引: 条数=%d  与 45 号轨迹吻合=%d  多=%d  少=%d  缺图=%d'
          % (len(idx), len(idx & set(t45)), len(idx - set(t45)), len(set(t45) - idx), len(miss)))
    print('  src_bytes=%s  n_ids=%s  generated=%s'
          % (ix.get('src_bytes'), ix.get('n_ids'), ix.get('generated')))

# 备份里的轨迹与源是否一致
def sha1(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


print('\n--- 备份文件与源文件 sha1 ---')
PAIRS = [
    (os.path.join(BK, '轨迹', 'pose_tracks_45号18646_配B.json'),
     os.path.join(SIG, 'pose_tracks_ylp640_256.json.bak_20261209')),
    (os.path.join(BK, '轨迹', 'pose_tracks_30号18555_当前.json'),
     os.path.join(SIG, 'pose_tracks_ylp640_256.json')),
    (os.path.join(BK, '项目文件', 'B_45号151段_1209_1739.tnproj.json'),
     r'P:\guoxi\SynologyDrive\Desktop\annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430'),
    (os.path.join(BK, '项目文件', 'C_45号146段_1209_0329.tnproj.json'),
     r'P:\guoxi\SynologyDrive\Desktop\annot_人物标记_只读项目文件.tnproj - 副本.json'),
]
for a, b in PAIRS:
    if not (os.path.isfile(a) and os.path.isfile(b)):
        print('  缺文件', a, os.path.isfile(a), b, os.path.isfile(b))
        continue
    ha, hb = sha1(a), sha1(b)
    print('  %-46s %s' % (os.path.basename(a), '一致' if ha == hb else '不一致！'))

# 备份里的 45 号人标与 45 号轨迹是否吻合
bp = os.path.join(BK, '项目文件', 'B_45号151段_1209_1739.tnproj.json')
with open(bp, encoding='utf-8') as f:
    bj = json.load(f)
a = ((bj.get('idlabel') or {}).get('variants') or {}).get('ylp640_256', {}).get('data', {}).get('assign') or {}
pairs = set()
for k, segs in a.items():
    for s in segs:
        for f in range(int(s['f0']), int(s['f1']) + 1):
            pairs.add((int(k), f))
print('\n备份里的 B 人标帧=%d  与 45 号轨迹吻合=%d  多=%d  少=%d'
      % (len(pairs), len(pairs & set(t45)), len(pairs - set(t45)), len(set(t45) - pairs)))
