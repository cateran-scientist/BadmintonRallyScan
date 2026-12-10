# -*- coding: utf-8 -*-
"""把只读项目文件恢复成备份里的 45 号那一版（B：45 号 / 151 段 / 18646 帧）。

只动 idlabel 一个键，其余字段一律沿用备份 B（实测与当前文件逐字段相同）。
idlabel.meta 换成备份里配套的「45号索引_meta.json」—— B 自带的那份指向 30 号轨迹，
是 12-09 17:39 快照时被 30 号污染的，留着会让文件自相矛盾。

用法：python _t_restore_ro.py            # 先干跑（DRY），打印将做什么
      python _t_restore_ro.py --go       # 真写
"""
import json
import os
import shutil
import subprocess
import sys

BASE = r'P:\guoxi\SynologyDrive\Desktop\badminton'
TARGET = os.path.join(BASE, 'annot_人物标记_只读项目文件.tnproj.json')
BK = os.path.join(BASE, '人物标记')
SRC_B = os.path.join(BK, '项目文件', 'B_45号151段_1209_1739.tnproj.json')
SRC_META45 = os.path.join(BK, '缩略图', '45号索引_meta.json')
SRC_TRACK45 = os.path.join(BK, '轨迹', 'pose_tracks_45号18646_配B.json')

GO = '--go' in sys.argv


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def counts(assign):
    segs = sum(len(x) for x in assign.values())
    frames = sum(int(s['f1']) - int(s['f0']) + 1
                 for x in assign.values() for s in x)
    return len(assign), segs, frames


def track_pairs(p):
    """轨迹的 (号, 帧) 集合。行号才是帧号，t 是秒。"""
    j = load(p)
    s = set()
    for fi, r in enumerate(j.get('rows') or []):
        for d in (r.get('dets') or []):
            s.add((int(d['id']), fi))
    return s


def main():
    if not os.path.isfile(TARGET):
        print('目标文件不存在：', TARGET)
        return 1
    cur = load(TARGET)
    b = load(B_SRC := SRC_B)
    meta45 = load(SRC_META45)

    # ---- 1. 确认备份 B 自身自洽，且与 45 号轨迹配套 ----
    vb = b['idlabel']['variants']['ylp640_256']['data']
    nid, nseg, nfr = counts(vb['assign'])
    print('备份 B：号 %d / 段 %d / 帧 %d / 名字 %d'
          % (nid, nseg, nfr, len(vb.get('names') or [])))
    tset = track_pairs(SRC_TRACK45)
    aset = set()
    for tid, segs in vb['assign'].items():
        for s in segs:
            for f in range(int(s['f0']), int(s['f1']) + 1):
                aset.add((int(tid), f))
    print('  与 45 号轨迹配套：轨迹 %d / 人标 %d / 交集 %d / 人标多 %d / 轨迹多 %d'
          % (len(tset), len(aset), len(tset & aset), len(aset - tset), len(tset - aset)))
    if tset != aset:
        print('  ★ 不配套，中止')
        return 1

    # ---- 2. 确认除 idlabel 外，B 与当前文件逐字段相同 ----
    diff = []
    for k in sorted(set(cur) | set(b)):
        if k == 'idlabel':
            continue
        a = json.dumps(cur.get(k), ensure_ascii=False, sort_keys=True)
        c = json.dumps(b.get(k), ensure_ascii=False, sort_keys=True)
        if a != c:
            diff.append(k)
    print('  除 idlabel 外不同的顶层键：%s' % (diff or '无'))
    if diff:
        print('  ★ 有别的字段不同，中止（不擅自覆盖）')
        return 1

    # ---- 3. 构造恢复内容 ----
    out = json.loads(json.dumps(b, ensure_ascii=False))
    out['idlabel']['meta']['ylp640_256'] = meta45
    ov = out['idlabel']['variants']['ylp640_256']['data']
    print('恢复后：号 %d / 段 %d / 帧 %d' % counts(ov['assign']))
    print('  idlabel.saved =', out['idlabel']['saved'])
    print('  meta.src_n_ids = %s  src_n_det = %s  src_bytes = %s'
          % (meta45.get('src_n_ids'), meta45.get('src_n_det'), meta45.get('src_bytes')))
    print('  （B 自带 meta 是 src_n_ids=%s src_bytes=%s → 换成 45 号配套那份）'
          % (b['idlabel']['meta']['ylp640_256'].get('src_n_ids'),
             b['idlabel']['meta']['ylp640_256'].get('src_bytes')))

    if not GO:
        print('\n[干跑] 没写任何文件。确认无误后加 --go 真写。')
        return 0

    # ---- 4. 改前留底：备份目录里已有逐字节相同的一份就不再新建（不存冗余）----
    import hashlib
    import time

    def sha1(p):
        h = hashlib.sha1()
        with open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    cur_sha = sha1(TARGET)
    same_as = None
    d = os.path.join(BK, '项目文件')
    for fn in sorted(os.listdir(d)):
        p = os.path.join(d, fn)
        if os.path.isfile(p) and sha1(p) == cur_sha:
            same_as = p
            break
    if same_as:
        print('\n改前留底：备份目录里已有逐字节相同的一份，不新建 ——', same_as)
    else:
        stamp = time.strftime('%Y%m%d_%H%M%S')
        bak = os.path.join(d, 'A_只读文件改前_%s.tnproj.json' % stamp)
        shutil.copy2(TARGET, bak)
        print('\n改前留底（新建）：', bak)

    # ---- 5. 临时解除只读 → 原子写 → 设回只读 ----
    subprocess.run(['attrib', '-R', TARGET], check=False)
    tmp = TARGET + '.%d.restore.tmp' % os.getpid()
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, TARGET)
    subprocess.run(['attrib', '+R', TARGET], check=False)

    # ---- 6. 回读断言 ----
    rb = load(TARGET)
    rv = rb['idlabel']['variants']['ylp640_256']['data']
    rn, rs, rf = counts(rv['assign'])
    ok = (rn, rs, rf) == (nid, nseg, nfr)
    ok = ok and rb['idlabel']['meta']['ylp640_256'].get('src_n_ids') == 45
    ok = ok and rv.get('names') == vb.get('names')
    ok = ok and json.dumps(rb['idlabel']['variants']['ylp640_256']['data']['assign'],
                           sort_keys=True) == json.dumps(vb['assign'], sort_keys=True)
    print('回读：号 %d / 段 %d / 帧 %d / meta.src_n_ids=%s / 断言%s'
          % (rn, rs, rf, rb['idlabel']['meta']['ylp640_256'].get('src_n_ids'),
             '通过' if ok else '★失败'))
    print('只读属性：', subprocess.run(['attrib', TARGET], capture_output=True,
                                    text=True).stdout.strip())
    print('字节数：%d' % os.path.getsize(TARGET))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
