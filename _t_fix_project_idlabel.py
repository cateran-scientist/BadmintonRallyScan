# -*- coding: utf-8 -*-
"""把「只读项目文件」里的人标换成当前 labels/ 那一版（只动 idlabel，别的一个字不改）。

背景：追踪号从 45 号重编成 30 号后，只读副本里存的还是旧编号的人标，
      拿它对着新轨迹看，名字全对不上（2026-12-09 17:39 的事故）。
用法：python _t_fix_project_idlabel.py [--write]
"""
import ctypes
import json
import os
import shutil
import sys
import time

P = r'P:\guoxi\SynologyDrive\Desktop\annot_人物标记_只读项目文件.tnproj.json'
LAB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'labels')
SIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sig')
V = 'ylp640_256'
WRITE = '--write' in sys.argv


def ro_off(p):
    if os.path.exists(p):
        os.chmod(p, 0o666)
        ctypes.windll.kernel32.SetFileAttributesW(str(p), 0x80)


def ro_on(p):
    os.chmod(p, 0o444)
    ctypes.windll.kernel32.SetFileAttributesW(str(p), 0x1)


live = json.load(open(os.path.join(LAB_DIR, 'identity_labels_%s.json' % V), encoding='utf-8'))
snap = {'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'variants': {V: live}, 'meta': {}}
mf = os.path.join(SIG_DIR, 'idlabel_%s' % V, 'meta.json')
if os.path.isfile(mf):
    snap['meta'][V] = json.load(open(mf, encoding='utf-8'))

J = json.load(open(P, encoding='utf-8'))
asg = live['data']['assign']
print('只读副本现在：号 %d 段 %d'
      % (len((J.get('idlabel') or {}).get('variants', {}).get(V, {}).get('data', {}).get('assign', {})),
         sum(len(v) for v in (J.get('idlabel') or {}).get('variants', {}).get(V, {}).get('data', {}).get('assign', {}).values())))
print('要换进去的：号 %d 段 %d' % (len(asg), sum(len(v) for v in asg.values())))

if not WRITE:
    print('（只算不写；加 --write 才落盘）')
    sys.exit(0)

bak = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   'labels/_project_ro_before_idfix_%s.json' % time.strftime('%Y%m%d_%H%M%S'))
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
