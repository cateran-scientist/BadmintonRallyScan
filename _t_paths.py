# -*- coding: utf-8 -*-
"""统一解析「项目数据现在的存放位置」—— 路径全部由参数决定，不再写死、不再回退老位置。

用法（脚本里 import 之后不需要额外传参，默认值来自命令行 / 环境变量）：

    python _t_xxx.py --project P:/.../annot.tnproj.json --video P:/tracknet/annot.mp4

    TN_PROJECT / TN_VIDEO 环境变量也可以。

项目数据的唯一住址是「与项目文件同名同级的项目文件夹」：

    annot.tnproj.json
    annot.tnproj/
      cache/    ← chroma_*.npz / identity_labels_<指纹8位>_<变体>.json / 慢放音频
      pose/     ← pose_tracks_<指纹8位>_<变体>.json
      model/    ← 身份模型
      thumbs/   ← 缩略图
      sig/      ← signal / ground / spec / posescan / friend_*
      exp/      ← 实验产出（本模块 out() 写这里）

旧的 P:/tracknet/sig、P:/tracknet/labels 已经被搬空，本模块**不再回退**；
找不到就抛 FileNotFoundError，让脚本当场说清楚缺什么。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path('P:/tracknet')
DEFAULT_PROJECT = Path('P:/guoxi/SynologyDrive/Desktop/badminton/annot.tnproj.json')
DEFAULT_VIDEO = ROOT / 'annot.mp4'


def _cfg():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--project', default=os.environ.get('TN_PROJECT') or str(DEFAULT_PROJECT))
    ap.add_argument('--video', default=os.environ.get('TN_VIDEO') or str(DEFAULT_VIDEO))
    return ap.parse_known_args()[0]


_CFG = _cfg()
PROJECT_JSON = Path(_CFG.project).expanduser().resolve()
VIDEO = Path(_CFG.video).expanduser().resolve()
PROJ_DIR = Path(str(PROJECT_JSON)[:-len('.json')]) if str(PROJECT_JSON).endswith('.json') \
    else PROJECT_JSON.with_suffix('')


def fingerprint(path=None):
    """视频指纹：前 1 MB 的 sha1（与 app_server.video_fp 同一口径）。"""
    p = Path(path) if path else VIDEO
    if not p.is_file():
        raise FileNotFoundError('视频不在：%s' % p)
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        h.update(f.read(1 << 20))
    return h.hexdigest()


def fp8(path=None):
    return fingerprint(path)[:8]


def _one(pattern, base, what):
    hits = sorted(Path(base).glob(pattern)) if Path(base).is_dir() else []
    if not hits:
        raise FileNotFoundError('项目文件夹里没有%s：%s / %s' % (what, base, pattern))
    return hits[0]


def sig(name):
    """项目文件夹 sig/ 下的文件（只读；不存在就报错）。"""
    p = PROJ_DIR / 'sig' / name
    if not p.is_file():
        raise FileNotFoundError('项目文件夹 sig/ 里没有：%s' % p)
    return p


def var_name(v='ylp640_256'):
    """项目文件夹里文件名带变体名的文件（cache / pose / model）。"""
    for d in (PROJ_DIR / 'cache', PROJ_DIR / 'pose', PROJ_DIR / 'model'):
        if d.is_dir():
            yield from d.glob('*%s*' % v)


def cache(v='ylp640_256', stem='chroma_lab3'):
    """cache/ 下的 .npz（例如 chroma_lab3_<变体>.npz）。"""
    return _one('%s*%s.npz' % (stem, v), PROJ_DIR / 'cache', '缓存 %s' % stem)


def cache_json(v='ylp640_256', stem='chroma_idlab_model'):
    """model/ 或 cache/ 下的模型 json。"""
    for d in (PROJ_DIR / 'model', PROJ_DIR / 'cache'):
        hits = sorted(Path(d).glob('%s*.json' % stem)) if Path(d).is_dir() else []
        if hits:
            return hits[0]
    raise FileNotFoundError('项目文件夹里没有模型：%s*%s.json' % (stem, v))


def idlab_json(v='ylp640_256'):
    """人标活文件：cache/identity_labels_<指纹8位>_<变体>.json。"""
    return _one('identity_labels_*_%s.json' % v, PROJ_DIR / 'cache', '人标')


def pose_json(v='ylp640_256'):
    """人形轨迹：pose/pose_tracks_<指纹8位>_<变体>.json。"""
    return _one('pose_tracks_*_%s.json' % v, PROJ_DIR / 'pose', '轨迹')


def project_json():
    if not PROJECT_JSON.is_file():
        raise FileNotFoundError('项目文件不在：%s' % PROJECT_JSON)
    return PROJECT_JSON


def load_idlab(v='ylp640_256'):
    """返回 (names, data)；data 含 names/assign。"""
    d = json.load(open(idlab_json(v), encoding='utf-8'))
    dd = d['data'] if 'data' in d else d
    return list(dd['names']), dd


def out(name):
    """实验产出写进项目文件夹的 exp/（不再写程序目录）。"""
    d = PROJ_DIR / 'exp'
    d.mkdir(parents=True, exist_ok=True)
    return d / name


if __name__ == '__main__':
    print('project', PROJECT_JSON)
    print('proj dir', PROJ_DIR)
    print('video', VIDEO, 'fp8', fp8() if VIDEO.is_file() else '(视频不在)')
    for k, f in (('lab3', cache), ('humanseg', lambda: cache(stem='chroma_humanseg')),
                 ('stats', lambda: cache(stem='chroma_idlab_stats')),
                 ('idlab', idlab_json), ('pose', pose_json),
                 ('model', cache_json), ('project', project_json)):
        try:
            p = f()
            print('%-9s OK  %s' % (k, p))
        except FileNotFoundError as e:
            print('%-9s MISS %s' % (k, e))
