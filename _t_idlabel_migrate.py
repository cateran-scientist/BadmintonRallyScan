# -*- coding: utf-8 -*-
"""身份标注迁移：追踪号整体重编号后，把旧人标按「帧 + 框坐标」搬到新轨迹号上。

背景（2026-12-10）：
  只读项目里的 45 号轨迹配 45 号人标（151 段，逐检测全覆盖）；
  重跑追踪后 annot 项目得到 31 号轨迹（18586 个检测-帧）。
  号变了，人和框没变，所以按「同一帧、框坐标完全相同」认出同一个检测，再把旧名字搬过去。

口径（任务书 §5.1）：
  - 同一帧里 bbox 四个数完全相同的框，才算同一个检测。
  - 每个检测-帧在旧标里取票最多的名字；相邻同名帧并成段。
  - 没有旧框可搬的检测-帧补 who = -1（未归人），否则页面会误以为这条已标完。
  - 旧标本来就「一个号多个名字」的，原样继承，不在这里改。

用法（默认只算不写）：
  python _t_idlabel_migrate.py
  python _t_idlabel_migrate.py --write-live        # 备份后写人标活文件
  python _t_idlabel_migrate.py --write-project     # 只把人标活文件抄进项目文件顶层 idlabel
  python _t_idlabel_migrate.py --write-live --write-project
      # 同时写两边；--write-project 会顺带更新 idlabel.meta
      # 项目文件其余顶层字段一个不动

路径都可以用参数覆盖：
  --old-track / --new-track / --old-labels / --labels / --project / --thumb-meta
  --variant ylp640_256
"""
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict

BASE = r'P:\guoxi\SynologyDrive\Desktop\badminton'
DEFAULT = dict(
    variant='ylp640_256',
    old_track=BASE + r'\annot_人物标记_只读项目文件.tnproj\pose\pose_tracks_va031819a_ylp640_256.json',
    new_track=BASE + r'\annot.tnproj\pose\pose_tracks_va031819a_ylp640_256.json',
    old_labels=BASE + r'\annot_人物标记_只读项目文件.tnproj\cache\identity_labels_va031819a_ylp640_256.json',
    labels=BASE + r'\annot.tnproj\cache\identity_labels_va031819a_ylp640_256.json',
    project=BASE + r'\annot.tnproj.json',
    thumb_meta=BASE + r'\annot.tnproj\thumbs\thumbs_va031819a_ylp640_256\meta.json',
    fps=30,
)


def parse_args(argv):
    opt = dict(DEFAULT)
    flags = set()
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('--write-live', '--write-project'):
            flags.add(a)
            i += 1
            continue
        if a.startswith('--'):
            k = a[2:].replace('-', '_')
            if k not in opt:
                raise SystemExit('未知参数：%s' % a)
            opt[k] = argv[i + 1]
            i += 2
            continue
        raise SystemExit('未知参数：%s' % a)
    opt['fps'] = int(opt['fps'])
    return opt, flags


def bkey(bbox):
    return ','.join('%.6f' % float(x) for x in bbox)


def frame_map(track, fps):
    """帧号 -> {框坐标键: 追踪号}；只用于「帧+框」配对。"""
    out = {}
    for r in track.get('rows') or []:
        f = int(round(float(r['t']) * fps))
        m = {}
        for d in (r.get('dets') or []):
            bb = d.get('bbox')
            if bb and len(bb) >= 4:
                m[bkey(bb)] = int(d['id'])
        out[f] = m
    return out


def frame_dets(track, fps):
    """帧号 -> [(追踪号, bbox)]；按新轨迹逐个检测补 -1 用。"""
    out = {}
    for r in track.get('rows') or []:
        f = int(round(float(r['t']) * fps))
        lst = []
        for d in (r.get('dets') or []):
            bb = d.get('bbox')
            if bb and len(bb) >= 4:
                lst.append((int(d['id']), bb))
        out[f] = lst
    return out


def migrate(opt):
    fps = opt['fps']
    old = json.load(open(opt['old_track'], encoding='utf-8'))
    new = json.load(open(opt['new_track'], encoding='utf-8'))
    lab = json.load(open(opt['old_labels'], encoding='utf-8'))
    data = lab['data'] if 'data' in lab else lab
    names = data['names']
    assign = {int(k): v for k, v in data['assign'].items()}

    old_by_f = frame_map(old, fps)
    new_by_f = frame_map(new, fps)
    new_dets = frame_dets(new, fps)

    who_at = defaultdict(dict)
    for oid, segs in assign.items():
        for s in segs:
            for f in range(int(s['f0']), int(s['f1']) + 1):
                who_at[f][oid] = int(s['who'])

    votes = defaultdict(lambda: defaultdict(Counter))
    n_map = n_lost = 0
    for f, m in old_by_f.items():
        nm = new_by_f.get(f, {})
        for k, oid in m.items():
            w = who_at.get(f, {}).get(oid)
            if w is None:
                continue
            if k in nm:
                votes[nm[k]][f][w] += 1
                n_map += 1
            else:
                n_lost += 1

    out = {}
    for nid, fr in votes.items():
        per = {f: c.most_common(1)[0][0] for f, c in fr.items()}
        segs = []
        for f in sorted(per):
            w = per[f]
            if segs and segs[-1]['who'] == w and f == segs[-1]['f1'] + 1:
                segs[-1]['f1'] = f
            else:
                segs.append({'f0': f, 'f1': f, 'who': w})
        out[nid] = segs

    # 没搬到的检测-帧补 who = -1
    filled = defaultdict(int)
    for f, lst in new_dets.items():
        for tid, _bb in lst:
            if f not in votes.get(tid, {}):
                out.setdefault(tid, []).append({'f0': f, 'f1': f, 'who': -1})
                filled[tid] += 1
    # 补完再合一次段（按帧排序后合并相邻同 who）
    for nid in out:
        per = {}
        for s in out[nid]:
            for f in range(s['f0'], s['f1'] + 1):
                per[f] = s['who']
        segs = []
        for f in sorted(per):
            w = per[f]
            if segs and segs[-1]['who'] == w and f == segs[-1]['f1'] + 1:
                segs[-1]['f1'] = f
            else:
                segs.append({'f0': f, 'f1': f, 'who': w})
        out[nid] = segs

    new_data = dict(data)
    new_data['assign'] = {str(k): v for k, v in sorted(out.items())}
    new_data['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    live = dict(lab)
    live['data'] = new_data
    live['saved'] = time.strftime('%Y-%m-%d %H:%M:%S')

    stat = dict(n_map=n_map, n_lost=n_lost, new_det=int(new.get('n_det') or 0),
                new_ids=int(new.get('n_ids') or 0), old_det=int(old.get('n_det') or 0),
                filled=dict(filled))
    return live, out, names, stat


def report(live, out, names, stat):
    print('旧轨迹检测 %d / 新轨迹检测 %d / 新号 %d'
          % (stat['old_det'], stat['new_det'], stat['new_ids']))
    print('按「帧+框」迁移成功 %d 个检测-帧；旧框在新轨迹已不存在 %d 个'
          % (stat['n_map'], stat['n_lost']))
    print('补 who=-1 的检测-帧 %d 个：%s'
          % (sum(stat['filled'].values()), dict(sorted(stat['filled'].items()))))
    print('新号拿到段 %d / %d' % (len(out), stat['new_ids']))
    n_bad = 0
    for nid in sorted(out):
        segs = out[nid]
        txt = '  '.join('%s %d~%d' % (names[s['who']] if s['who'] >= 0 else '未归', s['f0'], s['f1'])
                        for s in segs)
        mixed = len({s['who'] for s in segs if s['who'] >= 0})
        if mixed > 1:
            n_bad += 1
        print('  #%-3d %s%s' % (nid, txt, '   ← 同一号内身份切换（旧追踪算法 bug）' if mixed > 1 else ''))
    print('同一号内身份切换（不含未归）：%d 个' % n_bad)
    cnt = Counter()
    for segs in out.values():
        for s in segs:
            cnt[s['who']] += s['f1'] - s['f0'] + 1
    print('每人帧数：' + '，'.join('%s %d' % (names[w] if w >= 0 else '未归', n)
                                  for w, n in sorted(cnt.items())))
    total = sum(cnt.values())
    print('段覆盖检测-帧合计：%d（应等于新轨迹检测 %d）' % (total, stat['new_det']))
    return total


def write_live(live, opt):
    p = opt['labels']
    d = os.path.dirname(p)
    bakd = os.path.join(os.path.dirname(d), 'bak')
    os.makedirs(bakd, exist_ok=True)
    bak = os.path.join(bakd, 'identity_labels_之前_%s.json' % time.strftime('%Y%m%d_%H%M%S'))
    shutil.copyfile(p, bak)
    tmp = p + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(live, fh, ensure_ascii=False)
    os.replace(tmp, p)
    back = json.load(open(p, encoding='utf-8'))
    assert back['data']['assign'] == live['data']['assign'], '回读不一致'
    print('已写人标活文件：%s（备份 %s）' % (p, bak))


def write_project(live, opt):
    pj = opt['project']
    j = json.load(open(pj, encoding='utf-8'))
    before = {k: json.dumps(v, sort_keys=True, ensure_ascii=False) for k, v in j.items() if k != 'idlabel'}
    il = j.get('idlabel')
    if not isinstance(il, dict):
        raise SystemExit('项目文件里没有 idlabel 对象')
    v = opt['variant']
    il.setdefault('variants', {})[v] = live
    il['saved'] = time.strftime('%Y-%m-%d %H:%M:%S')
    mp = opt.get('thumb_meta')
    if mp and os.path.isfile(mp):
        il.setdefault('meta', {})[v] = json.load(open(mp, encoding='utf-8'))
        print('idlabel.meta[%s] 已换成新缩略图 meta' % v)
    # 先写 bak
    bakd = os.path.join(os.path.dirname(pj), 'annot.tnproj', 'bak')
    os.makedirs(bakd, exist_ok=True)
    bak = os.path.join(bakd, os.path.basename(pj) + '.' + time.strftime('%Y%m%d_%H%M%S'))
    shutil.copyfile(pj, bak)
    tmp = pj + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(j, fh, ensure_ascii=False)
    os.replace(tmp, pj)
    back = json.load(open(pj, encoding='utf-8'))
    after = {k: json.dumps(v2, sort_keys=True, ensure_ascii=False) for k, v2 in back.items() if k != 'idlabel'}
    if before != after:
        raise SystemExit('项目文件除 idlabel 外的字段被改动了，已中止（备份 %s）' % bak)
    if back['idlabel']['variants'][v] != live:
        raise SystemExit('项目文件 idlabel 回读与人标活文件不一致')
    print('已写项目文件 idlabel：%s（备份 %s）' % (pj, bak))
    print('其余顶层字段逐字段一致：%s' % ', '.join(sorted(before)))


def main():
    opt, flags = parse_args(sys.argv[1:])
    live, out, names, stat = migrate(opt)
    total = report(live, out, names, stat)
    assert total == stat['new_det'], '段覆盖与新轨迹检测数不一致，禁止落盘'
    if '--write-live' in flags:
        write_live(live, opt)
    else:
        print('（只算不写；加 --write-live 才写人标活文件）')
    if '--write-project' in flags:
        if '--write-live' in flags:
            write_project(live, opt)
        else:
            disk = json.load(open(opt['labels'], encoding='utf-8'))
            write_project(disk, opt)
    return 0


if __name__ == '__main__':
    sys.exit(main())
