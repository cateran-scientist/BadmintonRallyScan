# -*- coding: utf-8 -*-
"""只读盘点：找出与 B（45 号 / 151 段 / 18646 帧）配套的全部文件。"""
import json
import os
import time

ROOT = r'P:\tracknet'
SIG = os.path.join(ROOT, 'sig')
DESK = r'P:\guoxi\SynologyDrive\Desktop'

B = os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430')
C = os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj - 副本.json')


def mt(p):
    return time.strftime('%m-%d %H:%M:%S', time.localtime(os.path.getmtime(p)))


def show_meta(tag, p):
    print('--- %s 的 idlabel.meta ---' % tag)
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    m = ((j.get('idlabel') or {}).get('meta') or {})
    for v, body in m.items():
        print('  变体 %s:' % v)
        for k in sorted(body.keys()):
            print('     %-12s %s' % (k, body[k]))


show_meta('B', B)
show_meta('C', C)

print('\n--- 候选轨迹文件（sig/pose_tracks_*） ---')
for fn in sorted(os.listdir(SIG)):
    if not fn.startswith('pose_tracks_'):
        continue
    p = os.path.join(SIG, fn)
    if not os.path.isfile(p):
        continue
    try:
        with open(p, encoding='utf-8') as f:
            j = json.load(f)
    except Exception as e:
        print('  %-46s 读不出 %s' % (fn, e))
        continue
    rows = j.get('rows') or []
    ids = set()
    nd = 0
    for r in rows:
        for d in (r.get('dets') or []):
            nd += 1
            try:
                ids.add(int(d.get('id')))
            except Exception:
                pass
    print('  %-46s size=%-9d mtime=%s rows=%d dets=%d ids=%d maxid=%d path=%s'
          % (fn, os.path.getsize(p), mt(p), len(rows), nd, len(ids), max(ids) if ids else 0,
             j.get('path')))

print('\n--- 缩略图目录 ---')
for d in ('idlabel_ylp640_256', 'idlabel_ylp640_256_prev45'):
    dp = os.path.join(SIG, d)
    if not os.path.isdir(dp):
        print('  %-32s 不存在' % d)
        continue
    n = sum(1 for x in os.listdir(dp) if x.lower().endswith('.jpg'))
    print('  %-32s jpg=%d  文件数=%d' % (d, n, len(os.listdir(dp))))
    for fn in ('meta.json', 'index.json'):
        fp = os.path.join(dp, fn)
        if os.path.isfile(fp):
            print('     %-12s size=%-9d mtime=%s' % (fn, os.path.getsize(fp), mt(fp)))
    mp = os.path.join(dp, 'meta.json')
    if os.path.isfile(mp):
        with open(mp, encoding='utf-8') as f:
            m = json.load(f)
        print('     meta:', {k: m.get(k) for k in
                             ('variant', 'n_files', 'src_n_det', 'src_n_ids', 'src_bytes',
                              'src_mtime', 'video', 'generated', 'source')})

print('\n--- 身份模型与统计（sig/ 下 12-09 的相关文件） ---')
for fn in sorted(os.listdir(SIG)):
    p = os.path.join(SIG, fn)
    if not os.path.isfile(p):
        continue
    low = fn.lower()
    if not (low.startswith('chroma_idlab') or low.startswith('idlab_show')
            or low.startswith('chroma_humanseg') or low.startswith('chroma_agg')
            or low.startswith('chroma_fine') or low.startswith('chroma_mask3')
            or low.startswith('chroma_name')):
        continue
    print('  %-42s size=%-10d mtime=%s' % (fn, os.path.getsize(p), mt(p)))

print('\n--- labels/ 全部文件 ---')
LD = os.path.join(ROOT, 'labels')
for fn in sorted(os.listdir(LD)):
    p = os.path.join(LD, fn)
    if os.path.isfile(p):
        print('  %-56s size=%-9d mtime=%s' % (fn, os.path.getsize(p), mt(p)))

print('\n--- 桌面相关文件 ---')
for fn in sorted(os.listdir(DESK)):
    if 'tnproj' in fn or '人物' in fn:
        p = os.path.join(DESK, fn)
        if os.path.isfile(p):
            print('  %-58s size=%-9d mtime=%s' % (fn, os.path.getsize(p), mt(p)))
