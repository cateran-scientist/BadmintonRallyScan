# -*- coding: utf-8 -*-
"""把「只读项目文件」里的人标换成当前 labels/ 那一版（只动 idlabel，别的一个字不改）。

背景：追踪号从 45 号重编成 30 号后，只读副本里存的还是旧编号的人标，
      拿它对着新轨迹看，名字全对不上（2026-12-09 17:39 的事故）。
用法（路径全部由参数决定）：
  python _t_fix_project_idlabel.py [--target 只读项目文件] [--labels 人标] [--thumbs-meta 缩略图meta] [--write]
"""
import argparse
import ctypes
import json
import os
import shutil
import sys
import time

import _t_paths as TP

ap = argparse.ArgumentParser()
ap.add_argument('--target', default=r'P:\guoxi\SynologyDrive\Desktop\annot_人物标记_只读项目文件.tnproj.json')
ap.add_argument('--labels', default=None, help='默认取当前项目 cache/ 里的人标')
ap.add_argument('--thumbs-meta', default=None, help='默认取当前项目 thumbs/ 里同变体的 meta.json')
ap.add_argument('--variant', default='ylp640_256')
ap.add_argument('--write', action='store_true')
a = ap.parse_args()

P = a.target
V = a.variant
LAB_DIR = str(TP.PROJ_DIR / 'cache')
if a.labels:
    LAB = a.labels
else:
    LAB = str(TP.idlab_json(V))
if a.thumbs_meta:
    META = a.thumbs_meta
else:
    hits = sorted((TP.PROJ_DIR / 'thumbs').glob('thumbs_*_%s/meta.json' % V))
    META = str(hits[0]) if hits else ''
WRITE = a.write


def ro_off(p):
    if os.path.exists(p):
        os.chmod(p, 0o666)
        ctypes.windll.kernel32.SetFileAttributesW(str(p), 0x80)


def ro_on(p):
    os.chmod(p, 0o444)
    ctypes.windll.kernel32.SetFileAttributesW(str(p), 0x1)


live = json.load(open(LAB, encoding='utf-8'))
snap = {'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'variants': {V: live}, 'meta': {}}
if META and os.path.isfile(META):
    snap['meta'][V] = json.load(open(META, encoding='utf-8'))

J = json.load(open(P, encoding='utf-8'))
asg = live['data']['assign']
print('只读副本现在：号 %d 段 %d'
      % (len((J.get('idlabel') or {}).get('variants', {}).get(V, {}).get('data', {}).get('assign', {})),
         sum(len(v) for v in (J.get('idlabel') or {}).get('variants', {}).get(V, {}).get('data', {}).get('assign', {}).values())))
print('要换进去的：号 %d 段 %d' % (len(asg), sum(len(v) for v in asg.values())))

if not WRITE:
    print('（只算不写；加 --write 才落盘）')
    sys.exit(0)

bakdir = TP.PROJ_DIR / 'bak'
bakdir.mkdir(parents=True, exist_ok=True)
bak = str(bakdir / ('_project_ro_before_idfix_%s.json' % time.strftime('%Y%m%d_%H%M%S')))
shutil.copyfile(P, bak)
before = {k: v for k, v in J.items() if k != 'idlabel'}
J['idlabel'] = snap
tmp = P + '.tmp'
ro_off(P)
try:
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(J, f, ensure_ascii=False)
    os.replace(tmp, P)
finally:
    ro_on(P)

back = json.load(open(P, encoding='utf-8'))
asg2 = back['idlabel']['variants'][V]['data']['assign']
print('已写入。回读：号 %d 段 %d' % (len(asg2), sum(len(v) for v in asg2.values())))
print('其余字段与写入前一致：%s' % ({k: v for k, v in back.items() if k != 'idlabel'} == before))
print('只读属性 R=%s' % bool(ctypes.windll.kernel32.GetFileAttributesW(str(P)) & 0x1))
print('备份 %s' % bak)
