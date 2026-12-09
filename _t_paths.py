# -*- coding: utf-8 -*-
"""统一解析「项目数据现在的存放位置」。

2026-12-10 01:12 起，用户在 `P:/guoxi/SynologyDrive/Desktop/badminton/` 下建了按项目管理的数据目录：

    badminton/
      annot.tnproj.json                     ← 活项目文件（顶层 idlabel）
      annot.tnproj/cache/                   ← chroma_lab3 / chroma_humanseg / chroma_idlab_stats / 人标
      annot.tnproj/pose/                    ← pose_tracks_<项目>_<变体>.json
      annot.tnproj/model/                   ← chroma_idlab_model.json
      annot.tnproj/thumbs/                  ← 缩略图
      人物标记/                              ← 人工整理的备份（人标活文件 / 轨迹 / 项目文件 / 缩略图 / 身份模型与统计）

旧的 `P:/tracknet/sig/…`、`P:/tracknet/labels/identity_labels_<变体>.json` **已被移走**（不是删除）。
本模块先找新位置，找不到再回退旧位置，脚本不再各自写死路径。
"""
import json
from pathlib import Path

ROOT = Path('P:/tracknet')
BAD = Path('P:/guoxi/SynologyDrive/Desktop/badminton')
TB = BAD / 'annot.tnproj'


def _first(*cands):
    for p in cands:
        if p and Path(p).exists():
            return Path(p)
    return Path(cands[-1])


def var_name(v='ylp640_256'):
    """把变体名映射到项目前缀（项目 id 由 app 生成；这里按文件名前缀模糊匹配）。"""
    for d in (TB / 'cache', TB / 'pose', TB / 'model'):
        if not d.is_dir():
            continue
        for p in d.glob('*%s*' % v):
            yield p


def cache(v='ylp640_256', stem='chroma_lab3'):
    """cache/chroma_*.npz；回退旧 sig/。"""
    hits = [p for p in (TB / 'cache').glob('%s*%s.npz' % (stem, v))] if (TB / 'cache').is_dir() else []
    return _first(*hits, ROOT / 'sig' / ('%s_%s.npz' % (stem, v)))


def cache_json(v='ylp640_256', stem='chroma_idlab_model'):
    hits = [p for p in (TB / 'cache').glob('%s*.json' % stem)] if (TB / 'cache').is_dir() else []
    hits += [p for p in (TB / 'model').glob('%s*.json' % stem)] if (TB / 'model').is_dir() else []
    return _first(*hits, ROOT / 'sig' / ('%s.json' % stem))


def idlab_json(v='ylp640_256'):
    hits = [p for p in (TB / 'cache').glob('identity_labels_*_%s.json' % v)] if (TB / 'cache').is_dir() else []
    return _first(*hits,
                  BAD / '人物标记' / '人标活文件' / ('identity_labels_%s.json' % v),
                  ROOT / 'labels' / ('identity_labels_%s.json' % v))


def pose_json(v='ylp640_256'):
    hits = [p for p in (TB / 'pose').glob('pose_tracks_*_%s.json' % v)] if (TB / 'pose').is_dir() else []
    return _first(*hits,
                  BAD / '人物标记' / '轨迹' / ('pose_tracks_%s.json' % v),
                  ROOT / 'sig' / ('pose_tracks_%s.json' % v))


def project_json():
    return _first(BAD / 'annot.tnproj.json', BAD / '人物标记' / '项目文件' / 'annot_当前实验项目_30号101段.tnproj.json',
                  Path('P:/guoxi/SynologyDrive/Desktop/annot.tnproj.json'))


def load_idlab(v='ylp640_256'):
    """返回 (names, data)；data 含 names/assign。"""
    d = json.load(open(idlab_json(v), encoding='utf-8'))
    dd = d['data'] if 'data' in d else d
    return list(dd['names']), dd


def out(name):
    """实验产出仍写 P:/tracknet/sig/（这个目录是本仓库的，不会被 app 移走）。"""
    (ROOT / 'sig').mkdir(exist_ok=True)
    return ROOT / 'sig' / name


if __name__ == '__main__':
    for k, f in (('lab3', cache), ('humanseg', lambda: cache(stem='chroma_humanseg')),
                 ('stats', lambda: cache(stem='chroma_idlab_stats')),
                 ('idlab', idlab_json), ('pose', pose_json),
                 ('model', cache_json), ('project', project_json)):
        p = f()
        print('%-9s %s  %s' % (k, 'OK ' if Path(p).exists() else 'MISS', p))
