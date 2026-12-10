# -*- coding: utf-8 -*-
"""只读盘点：项目文件 / 人标活文件 / 机标轨迹 各自带不带身份标注，段数与号数各是多少。"""
import json, os, time

DESK = r'P:\guoxi\SynologyDrive\Desktop'
ROOT = r'P:\tracknet'

TARGETS = [
    ('A 只读项目文件', os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json')),
    ('C 只读项目-副本', os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj - 副本.json')),
    ('B 只读项目.bak_175430', os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430')),
    ('当前实验项目 annot', os.path.join(DESK, 'annot.tnproj.json')),
    ('_bak_project_1209_175430', os.path.join(ROOT, '_bak_project_1209_175430.json')),
]

LIVE = [
    ('活文件 现在', os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json')),
    ('活文件 bak_1754', os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json.bak_20261209_1754')),
    ('活文件 bak_1756', os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json.bak_20261209_1756')),
]


def seg_stats(asg):
    nseg = sum(len(v) for v in asg.values())
    nid = len(asg)
    frames = sum(int(s.get('f1', 0)) - int(s.get('f0', 0)) + 1 for v in asg.values() for s in v)
    perseg = {k: len(v) for k, v in asg.items()}
    return nid, nseg, frames, perseg


def head(path, label):
    st = os.stat(path) if os.path.isfile(path) else None
    print('=' * 70)
    print(label)
    print('  file :', path)
    if not st:
        print('  (不存在)')
        return None
    print('  size : %d  mtime: %s' % (st.st_size, time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(st.st_mtime))))
    try:
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print('  解析失败:', e)
        return None


def show_idlabel(tag, il):
    if not isinstance(il, dict):
        print('   %s: 没有' % tag)
        return
    vs = il.get('variants') or {}
    print('   %s: 有，saved=%s，变体=%s，meta变体=%s' % (tag, il.get('saved'), list(vs.keys()), list((il.get('meta') or {}).keys())))
    for v, body in vs.items():
        d = (body or {}).get('data') or {}
        asg = d.get('assign') or {}
        nid, nseg, frames, _ = seg_stats(asg)
        print('      %s: 号=%d 段=%d 帧=%d names=%s saved=%s' % (v, nid, nseg, frames, d.get('names'), (body or {}).get('saved')))


for label, p in TARGETS:
    j = head(p, label)
    if j is None:
        continue
    print('  top keys :', list(j.keys()))
    print('  version  :', j.get('version'), ' timebase:', j.get('timebase'), ' name:', j.get('name'))
    show_idlabel('idlabel', j.get('idlabel'))
    a = j.get('annot') or {}
    print('  annot keys:', list(a.keys()))
    if isinstance(a.get('idlabel'), dict):
        show_idlabel('annot.idlabel', a.get('idlabel'))

for label, p in LIVE:
    j = head(p, label)
    if j is None:
        continue
    print('  top keys :', list(j.keys()))
    d = j.get('data') or {}
    asg = d.get('assign') or {}
    nid, nseg, frames, perseg = seg_stats(asg)
    print('  saved=%s 号=%d 段=%d 帧=%d names=%s' % (j.get('saved'), nid, nseg, frames, d.get('names')))
    print('  每号段数:', dict(sorted(perseg.items(), key=lambda kv: int(kv[0]))))

TRACKS = [
    ('轨迹 当前', os.path.join(ROOT, 'sig', 'pose_tracks_ylp640_256.json')),
    ('轨迹 bak_20261209', os.path.join(ROOT, 'sig', 'pose_tracks_ylp640_256.json.bak_20261209')),
]
for label, p in TRACKS:
    j = head(p, label)
    if j is None:
        continue
    rows = j.get('rows') or []
    ids = set()
    ndet = 0
    for r in rows:
        for dd in (r.get('dets') or []):
            ndet += 1
            try:
                ids.add(int(dd.get('id')))
            except Exception:
                pass
    print('  rows=%d dets=%d ids=%d maxid=%s' % (len(rows), ndet, len(ids), max(ids) if ids else '-'))
