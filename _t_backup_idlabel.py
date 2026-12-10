# -*- coding: utf-8 -*-
"""把 12-09 的人物标记相关数据复制一份到桌面「人物标记」目录，原文件一律不动。

复制后逐个读回核对，写出备份清单。"""
import argparse
import hashlib
import json
import os
import shutil
import time

import _t_paths as TP

_ap = argparse.ArgumentParser()
_ap.add_argument('--root', default=str(TP.ROOT))
_ap.add_argument('--project', default=str(TP.PROJECT_JSON))
_ap.add_argument('--desk', default=r'P:\guoxi\SynologyDrive\Desktop')
_ap.add_argument('--dst', default=None, help='默认 桌面/人物标记')
_A = _ap.parse_known_args()[0]
ROOT = _A.root
SIG = str(TP.PROJ_DIR / 'sig')
LAB = str(TP.PROJ_DIR / 'bak' / 'identity_labels_legacy')
DESK = _A.desk
DST = _A.dst or os.path.join(DESK, '人物标记')
SEARCH = [str(TP.PROJ_DIR / 'cache'), str(TP.PROJ_DIR / 'sig'),
          str(TP.PROJ_DIR / 'bak' / 'sig_backups'),
          str(TP.PROJ_DIR / 'bak' / 'identity_labels_legacy'),
          str(TP.PROJ_DIR / 'exp')]


def resolve(src):
    """源文件按名字在项目文件夹的各个分类目录里找（程序目录已清空，不再回退）。"""
    if os.path.isfile(src):
        return src
    b = os.path.basename(src)
    for d in SEARCH:
        p = os.path.join(d, b)
        if os.path.isfile(p):
            return p
    return src

JOBS = [
    # (子目录, 源路径, 说明)
    ('01_项目文件', os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430'),
     'B：45 号 / 151 段 / 18646 帧，含你 16:56 改标'),
    ('01_项目文件', os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj - 副本.json'),
     'C：45 号 / 146 段 / 18646 帧，凌晨 3 点那版'),
    ('01_项目文件', os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json'),
     '只读项目文件现况：30 号 / 101 段 / 18555 帧（17:57 被改过）'),
    ('01_项目文件', os.path.join(DESK, 'annot.tnproj.json'),
     '当前实验项目：30 号 / 101 段 / 18555 帧'),
    ('01_项目文件', os.path.join(LAB, '_project_ro_before_idfix_20261209_175709.json'),
     '只读项目文件被我改之前的备份：45 号 / 151 段'),

    ('02_人标活文件', os.path.join(LAB, 'identity_labels_ylp640_256.json'),
     '活文件现况：30 号 / 101 段 / 18555 帧'),
    ('02_人标活文件', os.path.join(LAB, 'identity_labels_ylp640_256.json.bak_1209_175430'),
     '活文件备份：45 号 / 151 段 / 18646 帧'),
    ('02_人标活文件', os.path.join(LAB, 'identity_labels_ylp640_256.json.bak_20261209_175613'),
     '活文件备份：45 号 / 151 段 / 18646 帧'),
    ('02_人标活文件', os.path.join(LAB, 'identity_labels_ylp640_256.json.bak_20261209_170826'),
     '活文件备份：45 号 / 147 段 / 18646 帧（14:30 的中间版）'),

    ('03_轨迹', os.path.join(SIG, 'pose_tracks_ylp640_256.json.bak_20261209'),
     '45 号轨迹：18646 个框，是 B 和 C 的配套框与骨架'),
    ('03_轨迹', os.path.join(SIG, 'pose_tracks_ylp640_256.json'),
     '30 号轨迹现况：18555 个框'),
    ('03_轨迹', os.path.join(SIG, 'pose_tracks_ylp640_256.json.bak_1209_175430'),
     '30 号轨迹的 17:39 备份：18555 个框'),

    ('04_身份模型与统计', os.path.join(SIG, 'chroma_idlab_model.json'),
     '身份判定模型（白化欧氏），基于 45 号人标拟合'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_idlab_stats_ylp640_256.npz'),
     '色度统计缓存，45 号那一版的段级统计'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_humanseg_ylp640_256.npz'),
     '人形分割掩膜色度实验缓存'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_agg_ylp640_256.npz'), '色度聚合缓存'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_fine_ylp640_256.npz'), '逐帧色度缓存'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_mask3_ylp640_256.npz'), '掩膜三档缓存'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_name_ylp640_256.npz'), '名字相关色度缓存'),
    ('04_身份模型与统计', os.path.join(SIG, 'chroma_name2_ylp640_256.npz'), '名字相关色度缓存'),
    ('04_身份模型与统计', os.path.join(SIG, 'idlab_show_1_37.7.png'), '核对图 #1'),
    ('04_身份模型与统计', os.path.join(SIG, 'idlab_show_3_37.7.png'), '核对图 #3'),
    ('04_身份模型与统计', os.path.join(SIG, 'idlab_show_28_62.3.png'), '核对图 #28'),
    ('04_身份模型与统计', os.path.join(SIG, 'idlab_show_43_62.3.png'), '核对图 #43'),
]


def sha1_head(path, n=1024 * 1024):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        h.update(f.read(n))
    return h.hexdigest()


def describe(path):
    """读回一份文件，给出可核对的摘要。"""
    low = path.lower()
    if low.endswith('.json'):
        try:
            with open(path, encoding='utf-8') as f:
                j = json.load(f)
        except Exception as e:
            return 'JSON 读不出：%s' % e
        if isinstance(j, dict) and isinstance((j.get('data') or {}).get('assign'), dict):
            a = j['data']['assign']
            return '人标  号=%d 段=%d 帧=%d saved=%s' % (
                len(a), sum(len(v) for v in a.values()),
                sum(int(s['f1']) - int(s['f0']) + 1 for v in a.values() for s in v),
                j.get('saved'))
        if isinstance(j, dict) and j.get('format') == 'tracknet-project':
            v = ((j.get('idlabel') or {}).get('variants') or {}).get('ylp640_256')
            a = ((v or {}).get('data') or {}).get('assign') or {}
            return '项目文件  号=%d 段=%d 帧=%d saved=%s' % (
                len(a), sum(len(x) for x in a.values()),
                sum(int(s['f1']) - int(s['f0']) + 1 for x in a.values() for s in x),
                (v or {}).get('saved'))
        if isinstance(j, dict) and isinstance(j.get('rows'), list):
            ids, nd = set(), 0
            for r in j['rows']:
                for d in (r.get('dets') or []):
                    nd += 1
                    ids.add(int(d.get('id')))
            return '轨迹  帧=%d 框=%d 号=%d 最大号=%d path=%s' % (
                len(j['rows']), nd, len(ids), max(ids) if ids else 0, j.get('path'))
        return 'JSON（其它结构）'
    return '二进制'


def main():
    if os.path.isdir(DST):
        print('目标目录已存在，为防覆盖请先改名或删除：%s' % DST)
        return 1
    os.makedirs(DST)
    rows = []
    ok = True
    for sub, src, note in JOBS:
        src = resolve(src)
        if not os.path.isfile(src):
            print('缺源文件：%s' % src)
            ok = False
            continue
        dd = os.path.join(DST, sub)
        os.makedirs(dd, exist_ok=True)
        dst = os.path.join(dd, os.path.basename(src))
        shutil.copy2(src, dst)
        s_src, s_dst = os.path.getsize(src), os.path.getsize(dst)
        same = (s_src == s_dst) and (sha1_head(src) == sha1_head(dst))
        ok = ok and same
        rows.append({
            'sub': sub, 'name': os.path.basename(src), 'src': src, 'note': note,
            'size': s_src, 'mtime': time.strftime('%Y-%m-%d %H:%M:%S',
                                                  time.localtime(os.path.getmtime(src))),
            'same': same, 'desc_src': describe(src), 'desc_dst': describe(dst),
        })
        print('%-6s %-58s %10d  %s' % ('OK' if same else '不符', os.path.basename(src), s_src, note))

    vid = str(TP.VIDEO)
    vid_info = ''
    if os.path.isfile(vid):
        vid_info = '大小 %d 字节，修改时间 %s，前 1 MB 校验 %s' % (
            os.path.getsize(vid),
            time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(os.path.getmtime(vid))),
            sha1_head(vid))
    else:
        vid_info = '找不到 %s' % vid

    lines = []
    lines.append('# 人物标记备份清单')
    lines.append('')
    lines.append('备份时间：%s' % time.strftime('%Y-%m-%d %H:%M:%S'))
    lines.append('备份方式：复制，源文件一律未动。')
    lines.append('校验方式：逐个比对字节数与前 1 MB 的校验值，并对 JSON 重新读回统计。')
    lines.append('')
    lines.append('## 视频')
    lines.append('')
    lines.append('- 路径：`%s`' % vid)
    lines.append('- %s' % vid_info)
    lines.append('- 视频本体没有复制，轨迹与缩略图都绑定这一份视频。')
    lines.append('')
    lines.append('## 配套关系（已实测）')
    lines.append('')
    lines.append('- 45 号人标（B、C、三份活文件备份）与 45 号轨迹的「号 + 帧」集合')
    lines.append('  完全吻合：18,646 个，一帧不差。')
    lines.append('- 30 号人标（活文件、只读文件、annot 项目）与 30 号轨迹完全吻合：18,555 个。')
    lines.append('- 两版轨迹之间只有 2,380 个「号 + 帧」相同，编号几乎全部重排，')
    lines.append('  所以 45 号人标不能直接用在 30 号轨迹上。')
    lines.append('')
    for sub in ('01_项目文件', '02_人标活文件', '03_轨迹', '04_身份模型与统计'):
        lines.append('## %s' % sub)
        lines.append('')
        for r in rows:
            if r['sub'] != sub:
                continue
            lines.append('### `%s`' % r['name'])
            lines.append('')
            lines.append('- 来源：`%s`' % r['src'])
            lines.append('- 大小：%d 字节；修改时间：%s' % (r['size'], r['mtime']))
            lines.append('- 内容：%s' % r['note'])
            lines.append('- 源文件读回：%s' % r['desc_src'])
            lines.append('- 备份读回：%s' % r['desc_dst'])
            lines.append('- 校验：%s' % ('字节数与前 1 MB 校验值一致' if r['same'] else '不一致，需重做'))
            lines.append('')
    with open(os.path.join(DST, '备份清单.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    print('\n清单已写：%s' % os.path.join(DST, '备份清单.md'))
    print('全部校验通过' if ok else '有文件不一致，见上')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
