# -*- coding: utf-8 -*-
"""核对两套缩略图 index.tracks 与对应轨迹的 (号,帧) 集合吻合度，并数孤儿图。"""
import json
import os

SIG = r'P:\tracknet\sig'


def track_pairs(p):
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    s = set()
    for i, r in enumerate(j.get('rows') or []):
        for d in (r.get('dets') or []):
            s.add((int(d.get('id')), i))
    return s


def index_pairs(p):
    with open(p, encoding='utf-8') as f:
        ix = json.load(f)
    s = set()
    for k, fs in (ix.get('tracks') or {}).items():
        for f in fs:
            s.add((int(k), int(f)))
    return s, ix


CASES = [
    ('idlabel_ylp640_256', 'pose_tracks_ylp640_256.json'),
    ('idlabel_ylp640_256_prev45', 'pose_tracks_ylp640_256.json.bak_20261209'),
]
for d, tf in CASES:
    dp = os.path.join(SIG, d)
    ip, tp = os.path.join(dp, 'index.json'), os.path.join(SIG, tf)
    idx, ix = index_pairs(ip)
    ts = track_pairs(tp)
    files = set(x for x in os.listdir(dp) if x.lower().endswith('.jpg'))
    used = set('%d_%d.jpg' % (f, i) for i, f in idx)
    print('=' * 70)
    print('%s   index(号,帧)=%d  目录 jpg=%d  孤儿=%d'
          % (d, len(idx), len(files), len(files - used)))
    print('  index.n_ids=%s n_frames=%s generated=%s src_bytes=%s'
          % (ix.get('n_ids'), ix.get('n_frames'), ix.get('generated'), ix.get('src_bytes')))
    print('  vs %s: 轨迹=%d 吻合=%d index多=%d 轨迹多=%d'
          % (tf, len(ts), len(idx & ts), len(idx - ts), len(ts - idx)))
    if idx - ts:
        print('     index 多出样例:', sorted(idx - ts)[:10])
    if ts - idx:
        print('     轨迹多出样例:', sorted(ts - idx)[:10])
