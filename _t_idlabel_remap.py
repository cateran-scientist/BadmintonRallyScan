"""把身份标注从「旧一版追踪」迁移到「当前这版追踪」。

背景（2026-12-09）：
  另一个会话重跑了 640+256，sig/pose_tracks_ylp640_256.json 被覆盖，追踪号整体重新编号。
  用户已经按旧号标了 #1~#8（4711 帧），直接作废太可惜。

为什么能迁：
  两版是同一视频、同一模型的两次运行，长轨迹的帧集合几乎重合
  （旧 #7 -> 新 #6，J=0.997；旧 #1 -> 新 #1，J=0.998）。号变了，轨迹没变。

做法：
  1. 用「帧集合的 Jaccard」把旧号映射到新号，一对一贪心，只接受 J >= 0.85；
  2. 逐帧搬运：旧段 [f0,f1] 里每一帧 f，若新号也在这帧有框，就归给同一个 who；
  3. 按新号重新拼成连续段（同 who 且帧连续才合成一段）。

  低置信度的号（J < 0.85）整条不迁 —— 迁错比丢掉更糟，那些帧会退回「未分配」让用户重标。

用法（路径全部由参数决定）：
  python _t_idlabel_remap.py [--old-idx 旧索引] [--new-idx 新索引] [--labels 人标] [--apply]
  不带 --apply 只打印方案（不写盘）。
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import _t_paths as TP

_ap = argparse.ArgumentParser()
_ap.add_argument('--old-idx', default=None, help='默认取只读项目文件夹的缩略图索引')
_ap.add_argument('--new-idx', default=None, help='默认取当前项目文件夹的缩略图索引')
_ap.add_argument('--labels', default=None, help='默认取当前项目的人标活文件')
_ap.add_argument('--variant', default='ylp640_256')
_ap.add_argument('--apply', action='store_true')
_A = _ap.parse_known_args()[0]
V = _A.variant
OLD_IDX = _A.old_idx
if not OLD_IDX:
    hits = sorted(glob.glob(str(TP.PROJ_DIR.parent / 'annot_人物标记_只读项目文件.tnproj' /
                               'thumbs' / ('thumbs_*_%s' % V) / 'index.json')))
    OLD_IDX = hits[0] if hits else ''
NEW_IDX = _A.new_idx
if not NEW_IDX:
    hits = sorted(glob.glob(str(TP.PROJ_DIR / 'thumbs' / ('thumbs_*_%s' % V) / 'index.json')))
    NEW_IDX = hits[0] if hits else ''
LABELS = _A.labels or str(TP.idlab_json(V))
MIN_J = 0.85


def load_sets(p):
    d = json.load(open(p, encoding='utf-8'))
    return {k: set(v) for k, v in d['tracks'].items()}, d


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def build_map(O, N):
    """旧号 -> 新号，一对一：按 J 从高到低贪心，双方都不许重复用。"""
    pairs = []
    for ko, A in O.items():
        for kn, B in N.items():
            j = jac(A, B)
            if j >= MIN_J:
                pairs.append((j, ko, kn))
    pairs.sort(reverse=True)
    used_o, used_n, m = set(), set(), {}
    for j, ko, kn in pairs:
        if ko in used_o or kn in used_n:
            continue
        used_o.add(ko)
        used_n.add(kn)
        m[ko] = (kn, j)
    return m


def main():
    apply = _A.apply
    if not OLD_IDX or not os.path.isfile(OLD_IDX):
        print('旧索引不存在，请用 --old-idx 指定：%s' % OLD_IDX)
        return 2
    if not NEW_IDX or not os.path.isfile(NEW_IDX):
        print('新索引不存在，请用 --new-idx 指定：%s' % NEW_IDX)
        return 2
    O, ometa = load_sets(OLD_IDX)
    N, nmeta = load_sets(NEW_IDX)
    if ometa.get('src_bytes') == nmeta.get('src_bytes'):
        print('新旧索引指纹相同 —— 不用迁移。')
        return 0
    lab_raw = json.load(open(LABELS, encoding='utf-8'))
    lab = lab_raw['data']
    assign_old = lab.get('assign') or {}

    print('旧 %d 号 / %d 框（%s）'
          % (len(O), ometa['n_frames'], ometa.get('generated')))
    print('新 %d 号 / %d 框（%s）'
          % (len(N), nmeta['n_frames'], nmeta.get('generated')))
    marked = {k: v for k, v in assign_old.items()
              if any(s.get('who', -1) >= 0 for s in v)}
    print('用户已标 %d 个号：%s' % (len(marked), ', '.join('#' + k for k in sorted(marked, key=int))))

    mp = build_map(O, N)
    print('\n映射（J >= %.2f，一对一）：' % MIN_J)
    for ko in sorted(mp, key=int):
        kn, j = mp[ko]
        n_o = len(O[ko])
        n_n = len(N[kn])
        flag = '  <- 已标 %d 帧' % sum(s['f1'] - s['f0'] + 1 for s in marked.get(ko, [])
                                     if s.get('who', -1) >= 0) if ko in marked else ''
        print('  旧 #%-3s -> 新 #%-3s  J=%.3f  旧 %-4d 帧 / 新 %d 帧%s' % (ko, kn, j, n_o, n_n, flag))

    # 逐帧搬运
    new_assign = {}
    moved = lost = 0
    detail = []
    for ko, segs in assign_old.items():
        if ko not in mp:
            n = sum(s['f1'] - s['f0'] + 1 for s in segs if s.get('who', -1) >= 0)
            if n:
                detail.append('旧 #%s 没有对应（J < %.2f），丢弃 %d 帧' % (ko, MIN_J, n))
                lost += n
            continue
        kn = mp[ko][0]
        fs = N[kn]
        got = 0
        for s in segs:
            who = s.get('who', -1)
            if who < 0:
                continue
            for f in range(int(s['f0']), int(s['f1']) + 1):
                if f in fs:
                    new_assign.setdefault(kn, []).append((f, who))
                    got += 1
        n_marked = sum(s['f1'] - s['f0'] + 1 for s in segs if s.get('who', -1) >= 0)
        moved += got
        lost += n_marked - got
        if n_marked:
            detail.append('旧 #%s -> 新 #%s：%d / %d 帧搬过去' % (ko, kn, got, n_marked))

    # 拼成连续段：**每个新号的全部帧都要有归属**（没搬过来的补 who=-1）。
    # ★ 这一步不能省：如果只写 who>=0 的段，前端看到某号「没有任何未分配段」
    #   就会判定它已标完，那几帧漏标的部分永远轮不到用户去认。
    norm = {}
    for kn in N:
        who_of = {}
        for f, who in new_assign.get(kn, []):
            who_of[f] = who
        segs = []
        for f in sorted(N[kn]):
            w = who_of.get(f, -1)
            if segs and segs[-1]['who'] == w and segs[-1]['f1'] + 1 == f:
                segs[-1]['f1'] = f
            else:
                segs.append({'f0': f, 'f1': f, 'who': w})
        norm[kn] = segs

    print('\n迁移明细：')
    for d in detail:
        print('  ' + d)
    print('\n搬过去 %d 帧，丢掉 %d 帧（旧号在新数据里不存在的那部分）' % (moved, lost))
    un = [k for k in sorted(N, key=int) if not any(s['who'] >= 0 for s in norm.get(k, []))]
    print('新数据里完全没标注的号：%d 个（%s%s）'
          % (len(un), ', '.join('#' + k for k in un[:12]), ' …' if len(un) > 12 else ''))

    if not apply:
        print('\n（只是演练。要写盘请加 --apply）')
        return 0

    # 备份后用「逐帧」结果替换整份标注：旧号在新数据里已经没有意义，留着只会污染
    bakd = TP.PROJ_DIR / 'bak'
    bakd.mkdir(parents=True, exist_ok=True)
    bk = str(bakd / ('identity_labels_%s.preRemap-%s.json' % (V, time.strftime('%m%d-%H%M%S'))))
    shutil.copy2(LABELS, bk)
    lab['assign'] = norm
    lab['updated'] = time.strftime('%Y-%m-%dT%H:%M:%S')
    lab['remapped_from'] = dict(index_generated=ometa.get('generated'),
                                src_bytes=ometa.get('src_bytes'),
                                at=lab['updated'],
                                moved=moved, lost=lost)
    out = dict(saved=lab['updated'], data=lab, backup=os.path.basename(bk))
    tmp = LABELS + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False)
    os.replace(tmp, LABELS)
    back = json.load(open(LABELS, encoding='utf-8'))
    assert back['data']['assign'] == norm, '回读不一致'
    print('\n已写入 %s（备份 %s）' % (LABELS, os.path.basename(bk)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
