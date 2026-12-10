# -*- coding: utf-8 -*-
"""决定性核对：每份人标的「号+帧」集合，与每份轨迹的「号+帧」集合是否吻合。

吻合 = 这份人标就是配这份轨迹的。"""
import json
import os

ROOT = r'P:\tracknet'
SIG = os.path.join(ROOT, 'sig')
DESK = r'P:\guoxi\SynologyDrive\Desktop'


def track_pairs(p):
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    s = set()
    for i, r in enumerate(j.get('rows') or []):
        for d in (r.get('dets') or []):
            s.add((int(d.get('id')), i))
    return s, j


def assign_pairs(a):
    s = set()
    for k, segs in a.items():
        i = int(k)
        for sg in segs:
            for f in range(int(sg['f0']), int(sg['f1']) + 1):
                s.add((i, f))
    return s


def load_assign_from_project(p):
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    v = ((j.get('idlabel') or {}).get('variants') or {}).get('ylp640_256')
    return (v or {}).get('data', {}).get('assign') or {}


def load_assign_from_labels(p):
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    return (j.get('data') or {}).get('assign') or {}


TRACKS = {
    '轨迹30号(当前)': os.path.join(SIG, 'pose_tracks_ylp640_256.json'),
    '轨迹30号(bak_175430)': os.path.join(SIG, 'pose_tracks_ylp640_256.json.bak_1209_175430'),
    '轨迹45号(bak_20261209)': os.path.join(SIG, 'pose_tracks_ylp640_256.json.bak_20261209'),
}
LABELS = {
    'B 项目文件(45/151)': (load_assign_from_project,
                     os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430')),
    'C 项目文件(45/146)': (load_assign_from_project,
                     os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj - 副本.json')),
    '活文件(30/101)': (load_assign_from_labels,
                   os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json')),
    '活bak_1209_175430(45/151)': (load_assign_from_labels,
                              os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json.bak_1209_175430')),
    '活bak_175613(45/151)': (load_assign_from_labels,
                          os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json.bak_20261209_175613')),
    '活bak_170826(45/147)': (load_assign_from_labels,
                          os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json.bak_20261209_170826')),
}

tracks = {}
for name, p in TRACKS.items():
    if not os.path.isfile(p):
        print('缺文件', name, p)
        continue
    tracks[name] = track_pairs(p)

for lname, (fn, p) in LABELS.items():
    if not os.path.isfile(p):
        print('缺文件', lname, p)
        continue
    a = assign_pairs(fn(p))
    print('=' * 72)
    print('%s  帧=%d' % (lname, len(a)))
    for tname, (ts, tj) in tracks.items():
        only_lab = a - ts
        only_trk = ts - a
        print('   vs %-24s 轨迹帧=%-6d 吻合=%-6d 人标多=%-5d 轨迹多=%-5d %s'
              % (tname, len(ts), len(a & ts), len(only_lab), len(only_trk),
                 '★完全吻合' if not only_lab and not only_trk else ''))
        if only_lab and len(only_lab) <= 12:
            print('        人标多出的样例:', sorted(only_lab)[:12])
        if only_trk and len(only_trk) <= 12:
            print('        轨迹多出的样例:', sorted(only_trk)[:12])
