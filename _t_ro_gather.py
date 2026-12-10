# -*- coding: utf-8 -*-
"""给「只读项目」建项目文件夹，把 45 号身份链三件套归档进去（任务书 §4.5）。

背景：12-10 01:14 的搬移把 30 号那套搬进了 annot.tnproj/，老位置 sig/ 被清空，
只读项目（45 号）没有 assets、也没有项目文件夹 ⇒ 打开时退回老位置 ⇒ index.json 404。

做法（照 annot 已生效的写法，不发明新规矩）：
  pose/pose_tracks_v<fp8>_ylp640_256.json      ← sig/pose_tracks_ylp640_256.json.bak_20261209（移动）
  thumbs/thumbs_v<fp8>_ylp640_256/*.jpg        ← sig/idlabel_ylp640_256/*.jpg（移动，18646 张）
  thumbs/.../index.json + meta.json            ← 备份里的 45 号索引（复制，补 src_* 四字段）
  thumbs/.../<556 张补图>                      ← 备份里的 45 号补图（复制并覆盖）
  cache/identity_labels_v<fp8>_ylp640_256.json ← 项目文件里的 45 号人标（导出）
  项目文件写 assets + tracks[].fp              ← 临时解除只读 → 原子写 → 设回只读

用法：python _t_ro_gather.py          # 干跑，只列清单
      python _t_ro_gather.py --go     # 真搬
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = r'P:\tracknet'
BASE = r'P:\guoxi\SynologyDrive\Desktop\badminton'
PROJ = os.path.join(BASE, 'annot_人物标记_只读项目文件.tnproj.json')
PDIR = os.path.splitext(PROJ)[0]
BK = os.path.join(BASE, '人物标记')
VIDEO = r'P:\tracknet\annot.mp4'

OLD_SIG = os.path.join(ROOT, 'sig')
OLD_POSE = os.path.join(OLD_SIG, 'pose_tracks_ylp640_256.json.bak_20261209')
OLD_THUMBS = os.path.join(OLD_SIG, 'idlabel_ylp640_256')

SRC_INDEX = os.path.join(BK, '缩略图', '45号索引_index.json')
SRC_META = os.path.join(BK, '缩略图', '45号索引_meta.json')
SRC_FIX = os.path.join(BK, '缩略图', '45号补图_556张')
SRC_TRACK_BK = os.path.join(BK, '轨迹', 'pose_tracks_45号18646_配B.json')

VARIANT = 'ylp640_256'
OWNER = 'annot_人物标记_只读项目文件'
FP_HEAD = 1 << 20

GO = '--go' in sys.argv


def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def sha1(p):
    h = hashlib.sha1()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def video_fp(path):
    """与 app_server.video_fp 同一套算法：大小 + 前 1 MB 的 sha1。"""
    st = os.stat(path)
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        h.update(f.read(FP_HEAD))
    return {'size': int(st.st_size), 'hash': h.hexdigest()}


def stat_id(f):
    st = os.stat(f)
    return int(st.st_size), int(st.st_mtime)


def counts(assign):
    segs = sum(len(x) for x in assign.values())
    frames = sum(int(s['f1']) - int(s['f0']) + 1
                 for x in assign.values() for s in x)
    return len(assign), segs, frames


def main():
    if not os.path.isfile(PROJ):
        print('项目文件不存在：', PROJ)
        return 1
    proj = load(PROJ)

    # ---------- 1. 指纹 ----------
    fp = video_fp(VIDEO)
    fp8 = fp['hash'][:8]
    print('视频指纹：%s  前 8 位 %s  大小 %d' % (fp['hash'], fp8, fp['size']))

    # ---------- 2. 45 号三件套自洽 ----------
    idx = load(SRC_INDEX)
    meta = load(SRC_META)
    need = set()
    for tid, fs in (idx.get('tracks') or {}).items():
        for f in fs:
            need.add('%s_%s.jpg' % (f, tid))
    have = set(x for x in os.listdir(OLD_THUMBS) if x.endswith('.jpg'))
    print('45 号索引需要 %d 张；老位置有 %d 张；缺 %d；多 %d'
          % (len(need), len(have), len(need - have), len(have - need)))
    if need != have:
        print('★ 老位置与 45 号索引不配套，中止')
        return 1

    fix = set(x for x in os.listdir(SRC_FIX) if x.endswith('.jpg'))
    print('补图 %d 张，全在需要集合里：%s' % (len(fix), fix <= need))
    if not fix <= need:
        print('★ 补图里有 45 号不需要的文件，中止')
        return 1

    pose_bytes, pose_mtime = stat_id(OLD_POSE)
    print('45 号轨迹：%d 字节（meta 记 %s）' % (pose_bytes, meta.get('src_bytes')))
    if int(meta.get('src_bytes') or -1) != pose_bytes:
        print('★ 轨迹字节数与 meta 不符，中止')
        return 1
    same_pose = sha1(OLD_POSE) == sha1(SRC_TRACK_BK)
    print('老位置 45 号轨迹与备份里那份内容相同：%s（备份有底，移动安全）' % same_pose)
    if not same_pose:
        print('★ 两份轨迹内容不同，中止（不擅自挑一份）')
        return 1

    idl = proj['idlabel']['variants'][VARIANT]
    nid, nseg, nfr = counts(idl['data']['assign'])
    print('项目文件里的人标：号 %d / 段 %d / 帧 %d / 名字 %d'
          % (nid, nseg, nfr, len(idl['data'].get('names') or [])))
    if (nid, nfr) != (int(meta.get('src_n_ids') or 0), int(meta.get('src_n_det') or 0)):
        print('★ 人标与 meta 记的号数/帧数不符，中止')
        return 1

    # ---------- 3. 目标路径 ----------
    pose_dst = os.path.join(PDIR, 'pose', 'pose_tracks_v%s_%s.json' % (fp8, VARIANT))
    thumbs_dst = os.path.join(PDIR, 'thumbs', 'thumbs_v%s_%s' % (fp8, VARIANT))
    idl_dst = os.path.join(PDIR, 'cache', 'identity_labels_v%s_%s.json' % (fp8, VARIANT))
    bak_dir = os.path.join(PDIR, 'bak')

    print('\n将建立：%s' % PDIR)
    print('  pose/    ← 移动 %s（%d 字节）' % (os.path.basename(OLD_POSE), pose_bytes))
    print('  thumbs/  ← 移动 %d 张 jpg + 复制 index.json / meta.json + 覆盖 %d 张补图'
          % (len(have), len(fix)))
    print('  cache/   ← 导出 45 号人标活文件（%d 字节级）' % 0)
    print('  bak/     ← 项目文件改前一份')
    print('项目文件：写 assets（pose / thumbs / idlabel 三条）+ tracks[].fp；临时解只读再设回')

    if not GO:
        print('\n[干跑] 没动任何文件。确认无误后加 --go 真搬。')
        return 0

    # ---------- 4. 建目录 ----------
    for d in (os.path.dirname(pose_dst), thumbs_dst, os.path.dirname(idl_dst), bak_dir):
        os.makedirs(d, exist_ok=True)

    # ---------- 5. 改前把项目文件放进 bak/ ----------
    stamp = time.strftime('%Y%m%d_%H%M%S')
    bakp = os.path.join(bak_dir, '%s.%s' % (os.path.basename(PROJ), stamp))
    shutil.copy2(PROJ, bakp)
    print('\n改前留底：', bakp)

    # ---------- 6. 轨迹（移动） ----------
    os.replace(OLD_POSE, pose_dst)
    print('轨迹已移动 →', pose_dst)

    # ---------- 7. 缩略图（移动 jpg） ----------
    n_mv = 0
    for fn in sorted(have):
        os.replace(os.path.join(OLD_THUMBS, fn), os.path.join(thumbs_dst, fn))
        n_mv += 1
    print('缩略图已移动 %d 张' % n_mv)

    # ---------- 8. 补图（复制覆盖） ----------
    n_cp = 0
    for fn in sorted(fix):
        shutil.copy2(os.path.join(SRC_FIX, fn), os.path.join(thumbs_dst, fn))
        n_cp += 1
    print('补图已覆盖 %d 张' % n_cp)

    # ---------- 9. index.json（补 src_* 四字段，与 annot 的写法一致）+ meta.json ----------
    idx_out = dict(idx)
    idx_out['src_n_det'] = int(meta.get('src_n_det') or 0)
    idx_out['src_n_ids'] = int(meta.get('src_n_ids') or 0)
    idx_out['src_bytes'] = int(meta.get('src_bytes') or 0)
    idx_out['src_mtime'] = int(meta.get('src_mtime') or 0)
    idx_p = os.path.join(thumbs_dst, 'index.json')
    with open(idx_p, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(idx_out, f, ensure_ascii=False)
    shutil.copy2(SRC_META, os.path.join(thumbs_dst, 'meta.json'))
    print('index.json / meta.json 已写入（index 补了 src_n_det/src_n_ids/src_bytes/src_mtime）')

    # ---------- 10. 人标活文件（导出到 cache/） ----------
    with open(idl_dst, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(idl, f, ensure_ascii=False)
    print('人标活文件已导出 →', idl_dst)

    # ---------- 11. 项目文件写 assets + tracks[].fp ----------
    pb, pm = stat_id(pose_dst)
    ib, im = stat_id(idx_p)
    lb, lm = stat_id(idl_dst)
    assets = [
        {'kind': 'pose', 'path': 'pose/pose_tracks_v%s_%s.json' % (fp8, VARIANT),
         'fp': fp['hash'], 'variant': VARIANT,
         'generated': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(pm)),
         'owner': OWNER, 'src': 'sig/pose_tracks_%s.json' % VARIANT,
         'bytes': pb, 'mtime': pm},
        {'kind': 'thumbs', 'path': 'thumbs/thumbs_v%s_%s' % (fp8, VARIANT),
         'fp': fp['hash'], 'variant': VARIANT,
         'generated': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(im)),
         'owner': OWNER, 'src': 'sig/idlabel_%s/index.json' % VARIANT,
         'bytes': ib, 'mtime': im, 'n_files': len(need), 'index_bytes': ib,
         'thumb_src_bytes': pb, 'thumb_src_mtime': pm,
         'thumb_src_n_ids': int(meta.get('src_n_ids') or 0),
         'thumb_src_n_det': int(meta.get('src_n_det') or 0)},
        {'kind': 'idlabel', 'path': 'cache/identity_labels_v%s_%s.json' % (fp8, VARIANT),
         'fp': fp['hash'], 'variant': VARIANT,
         'generated': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(lm)),
         'owner': OWNER, 'src': 'labels/identity_labels_%s.json' % VARIANT,
         'bytes': lb, 'mtime': lm},
    ]
    out = json.loads(json.dumps(proj, ensure_ascii=False))
    out['assets'] = assets
    for t in (out.get('tracks') or []):
        t['fp'] = fp['hash']
    subprocess.run(['attrib', '-R', PROJ], check=False)
    tmp = PROJ + '.%d.gather.tmp' % os.getpid()
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, PROJ)
    subprocess.run(['attrib', '+R', PROJ], check=False)
    print('项目文件已写 assets（3 条）+ tracks[].fp，只读属性已设回')

    # ---------- 12. 回读断言 ----------
    rb = load(PROJ)
    ok = True
    for e in rb.get('assets') or []:
        d = os.path.join(PDIR, str(e['path']).replace('/', os.sep))
        if e['kind'] == 'thumbs':
            d = os.path.join(d, 'index.json')
        if not os.path.isfile(d):
            print('★ assets 指到的文件不存在：', d)
            ok = False
    got = set(x for x in os.listdir(thumbs_dst) if x.endswith('.jpg'))
    print('回读：thumbs %d 张（应 %d）%s' % (len(got), len(need), '' if got == need else ' ★不符'))
    ok = ok and got == need
    ix2 = load(idx_p)
    print('回读：index 号 %d / 帧 %d / src_bytes %s'
          % (len(ix2['tracks']), sum(len(v) for v in ix2['tracks'].values()),
             ix2.get('src_bytes')))
    ok = ok and int(ix2.get('src_bytes') or -1) == os.path.getsize(pose_dst)
    rv = rb['idlabel']['variants'][VARIANT]['data']
    print('回读：项目文件人标 号 %d / 段 %d / 帧 %d；assets %d 条；tracks fp %s'
          % (counts(rv['assign']) + (len(rb.get('assets') or []),
                                     str((rb.get('tracks') or [{}])[0].get('fp'))[:12])))
    print('只读属性：', subprocess.run(['attrib', PROJ], capture_output=True,
                                    text=True).stdout.strip())
    print('断言%s' % ('通过' if ok else '★失败'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
