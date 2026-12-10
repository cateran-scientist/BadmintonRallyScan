# -*- coding: utf-8 -*-
"""把「身份标注（人标）」塞进 annot 项目文件，并做一个只读的冷冻副本。

背景：项目文件（*.tnproj.json）原来只装「人标事件 + 视频轨道 + 界面开关」，
身份标注（哪几段追踪号其实是同一个人）另存在 labels/identity_labels_<变体>.json。
项目文件是唯一真相 —— 所以人标也要进去，否则换个机器 / 清过 labels/ 就没了。

用法：
    python _t_project_idlabel.py              # 生成只读副本 + 尽力注入原项目文件
    python _t_project_idlabel.py --no-ro      # 只注入
    python _t_project_idlabel.py --only-ro    # 只做只读副本

★ 8766 开着项目时，前端每 3 秒上报播放头都会重写项目文件（节流 1 s）——
  原文件里的 idlabel 会被旧代码的服务覆盖掉。所以：
  ① **只读副本先做**（内容在内存里注入，与服务无关，必定带人标）；
  ② 原文件尽力注入（回读校验，被覆盖就重试 3 次）；
  ③ 真正长期生效要等服务重启：新版 project_snapshot() 每次写项目都自动带上 idlabel。
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys
import time

import _t_paths as TP

_ap = argparse.ArgumentParser()
_ap.add_argument('--project', default=str(TP.PROJECT_JSON))
_ap.add_argument('--ro-copy', default=r'P:\guoxi\SynologyDrive\Desktop\annot_人物标记_只读项目文件.tnproj.json')
_ap.add_argument('--labels', default=str(TP.PROJ_DIR / 'cache'))
_ap.add_argument('--thumbs', default=str(TP.PROJ_DIR / 'thumbs'))
_ap.add_argument('--no-ro', action='store_true')
_ap.add_argument('--only-ro', action='store_true')
_A = _ap.parse_known_args()[0]

PROJ = _A.project
RO_COPY = _A.ro_copy
LABEL_DIR = _A.labels
THUMB_DIR = _A.thumbs
BAK_DIR = str(TP.PROJ_DIR / 'bak')
KEY = 'idlabel'


def collect():
    """跟 app_server.idlabel_snapshot() 同一口径：变体 → 人标文件，外加裁图 meta。"""
    out = {'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'variants': {}, 'meta': {}}
    for fn in sorted(os.listdir(LABEL_DIR)):
        m = re.fullmatch(r'identity_labels_(?:[0-9a-f]{8}_)?([A-Za-z0-9_]{1,40})\.json', fn)
        if not m:
            continue
        with open(os.path.join(LABEL_DIR, fn), encoding='utf-8') as f:
            j = json.load(f)
        if not isinstance((j.get('data') or {}).get('assign'), dict):
            continue
        v = m.group(1)
        out['variants'][v] = j
        hits = sorted(glob.glob(os.path.join(THUMB_DIR, 'thumbs_*_%s' % v, 'meta.json')))
        if hits:
            with open(hits[0], encoding='utf-8') as f:
                out['meta'][v] = json.load(f)
    return out


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def ro_flag(path):
    """Windows 的只读属性位（attrib 的那个 R）。"""
    import ctypes
    return bool(ctypes.windll.kernel32.GetFileAttributesW(str(path)) & 0x1)


def make_ro(src_obj, dst):
    """把（内存里的）项目内容写成只读副本；已存在就先解只读再覆盖（幂等）。

    ★ 只靠 os.chmod(0o444) 在这台机器上会被云盘同步客户端清掉，
      所以再补一道 Windows 原生 `attrib +R`，并以属性位为准做校验。
    """
    if os.path.exists(dst):
        os.chmod(dst, 0o666)
        if os.name == 'nt':
            shutil.which('attrib') and os.system('attrib -R "%s" >nul' % dst)
    write_json(dst, src_obj)
    os.chmod(dst, 0o444)
    if os.name == 'nt':
        os.system('attrib +R "%s" >nul' % dst)
    return dst


def inject(dst=PROJ, snap=None, tries=3):
    """把 idlabel 写进运行中的项目文件；被服务覆盖就重试。"""
    os.makedirs(BAK_DIR, exist_ok=True)
    bak = os.path.join(BAK_DIR, 'annot.tnproj.beforeIdlabel.%s.json'
                       % time.strftime('%Y%m%d_%H%M%S'))
    shutil.copy2(dst, bak)
    for _ in range(tries):
        with open(dst, encoding='utf-8') as f:
            j = json.load(f)
        others = {k: v for k, v in j.items() if k != KEY}
        j[KEY] = snap
        write_json(dst, j)
        time.sleep(0.4)
        with open(dst, encoding='utf-8') as f:
            back = json.load(f)
        if back.get(KEY) and {k: v for k, v in back.items() if k != KEY} == others:
            return True, bak
    return False, bak


def main():
    snap = collect()
    if not snap['variants']:
        print('项目 cache/ 下没有人标文件，什么也没做')
        return 1
    print('[idlabel] 变体 %s；assign 条数 %s' % (
        list(snap['variants']),
        {v: len(x['data']['assign']) for v, x in snap['variants'].items()}))

    with open(PROJ, encoding='utf-8') as f:
        proj = json.load(f)            # 原项目内容（可能被服务重写，只读一次快照）
    proj[KEY] = snap

    if not _A.no_ro:
        make_ro(proj, RO_COPY)
        writable = True
        try:
            with open(RO_COPY, 'a', encoding='utf-8'):
                pass
        except PermissionError:
            writable = False
        with open(RO_COPY, encoding='utf-8') as f:
            c = json.load(f)
        idl = c.get(KEY) or {}
        names = ((((idl.get('variants') or {}).get('ylp640_256') or {})
                  .get('data') or {}).get('names') or [])
        print('[只读副本] %s' % RO_COPY)
        print('  只读属性 R=%s；能否写入=%s（os.access W=%s）'
              % (ro_flag(RO_COPY), writable, os.access(RO_COPY, os.W_OK)))
        print('  %d B；annot 字段 %d；tracks %d 条；idlabel 变体 %s；names %s'
              % (os.path.getsize(RO_COPY), len(c.get('annot') or {}),
                 len(c.get('tracks') or []), list((idl.get('variants') or {})), names))
        if writable:
            print('  ⚠ 只读没设上')

    if not _A.only_ro:
        ok, bak = inject(PROJ, snap)
        print('[原项目文件] %s（备份 %s）' % ('已写入' if ok else '写入后被运行中的服务覆盖',
                                          bak))
        if not ok:
            print('  重启 8766 后，每次保存都会自动带上 idlabel（新版 project_snapshot）')
    return 0


if __name__ == '__main__':
    sys.exit(main())
