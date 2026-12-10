# -*- coding: utf-8 -*-
"""迁移后身份标注体检：用 22 段指纹（66 维）复核人标名字，并给未归帧出建议。

输入（全部绝对路径，默认指向 annot 项目）：
  轨迹  annot.tnproj/pose/pose_tracks_va031819a_ylp640_256.json
  人标  annot.tnproj/cache/identity_labels_va031819a_ylp640_256.json
  指纹  annot.tnproj/cache/fine_seg_new_va031819a_ylp640_256.npz
  模型  annot.tnproj/model/chroma_idlab_model_g22.json

只读，不写人标。距离一律用模型文件里的 weight 算白化欧氏距离，
阈值也用模型里的 threshold（本场馆标定值，绝对距离）。

用法：
  python _t_idlab_check.py
  python _t_idlab_check.py --report <输出 md> --boot 200
"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(r'P:\guoxi\SynologyDrive\Desktop\badminton')
TB = BASE / 'annot.tnproj'
DEFAULT = dict(
    track=str(TB / 'pose' / 'pose_tracks_va031819a_ylp640_256.json'),
    old_track=str(BASE / 'annot_人物标记_只读项目文件.tnproj' / 'pose' /
                  'pose_tracks_va031819a_ylp640_256.json'),
    labels=str(TB / 'cache' / 'identity_labels_va031819a_ylp640_256.json'),
    fine=str(TB / 'cache' / 'fine_seg_new_va031819a_ylp640_256.npz'),
    model=str(TB / 'model' / 'chroma_idlab_model_g22.json'),
    report=str(TB / 'report' / ('identity_check_%s.md' % time.strftime('%Y%m%d_%H%M%S'))),
    flags=str(TB / 'thumbs' / 'thumbs_va031819a_ylp640_256' / 'flags.json'),
    boot='100',
)
FPS = 30
MIN_SEG = 20          # 段长不足 20 帧不进质心，也不给建议（任务书 §6.1）
MIN_PX = 8
NF_T, NF_L, NF_F = 24, 24, 12
O_TH_L = NF_T
O_SH_L = NF_T + 2 * NF_L
O_F_L = NF_T + 4 * NF_L
O_F_R = O_F_L + NF_F


def parse(argv):
    o = dict(DEFAULT)
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith('--'):
            k = a[2:]
            if k not in o:
                raise SystemExit('未知参数：%s' % a)
            o[k] = argv[i + 1]
            i += 2
        else:
            raise SystemExit('未知参数：%s' % a)
    o['boot'] = int(o['boot'])
    return o


def chop(n, k):
    out = [[] for _ in range(k)]
    for i in range(n):
        b = min(k - 1, int(((i + 0.5) / n) * k))
        out[b].append(i)
    return out


def leg_side(n_up, n_knee, n_dn, side):
    off = 0 if side == 'L' else NF_L
    up = [[O_TH_L + off + i for i in c] for c in chop(16, n_up)]
    kb = [O_TH_L + off + i for i in range(16, 24)] + [O_SH_L + off + i for i in range(8)]
    knee = [[kb[i] for i in c] for c in chop(16, n_knee)]
    dn = [[O_SH_L + off + (i + 8) for i in c] for c in chop(16, n_dn)]
    return up, knee, dn


def make_groups(cfg):
    g = []
    for j, c in enumerate(chop(NF_T, cfg['n_torso'])):
        g.append(list(c))
    upL, kneeL, dnL = leg_side(cfg['n_up'], cfg['n_knee'], cfg['n_dn'], 'L')
    upR, kneeR, dnR = leg_side(cfg['n_up'], cfg['n_knee'], cfg['n_dn'], 'R')
    for j in range(cfg['n_up']):
        g.append(upL[j] + upR[j])
    for j in range(cfg['n_knee']):
        for kn in (kneeL, kneeR):
            g.append(kn[j])
    for j in range(cfg['n_dn']):
        g.append(dnL[j] + dnR[j])
    g.append(list(range(O_F_L, O_F_L + NF_F)) + list(range(O_F_R, O_F_R + NF_F)))
    return g


def tstr(f):
    t = f / float(FPS)
    m = int(t // 60)
    s = t - 60 * m
    return '%d:%05.2f' % (m, s)


def bkey(bb):
    return ','.join('%.6f' % float(x) for x in bb)


def main():
    opt = parse(sys.argv[1:])
    model = json.load(open(opt['model'], encoding='utf-8'))
    names = json.load(open(opt['labels'], encoding='utf-8'))['data']['names']
    assign = {int(k): v for k, v in
              json.load(open(opt['labels'], encoding='utf-8'))['data']['assign'].items()}
    tr = json.load(open(opt['track'], encoding='utf-8'))
    z = np.load(opt['fine'])
    F, FN, DONE, META = z['f'], z['fn'].astype(np.float32), z['done'], z['meta']
    groups = make_groups(model['config'])
    nseg = len(groups)
    dim = nseg * 3
    W = np.array(model['weight'], np.float64)
    TH = float(model['threshold'])
    print('模型：%d 段 / %d 维，阈值 %.2f' % (nseg, dim, TH))
    assert len(W) == dim

    row = {}
    for k in range(len(META)):
        row[(int(META[k][0]), int(META[k][1]))] = k

    # ---- 段指纹：与 _t_model_g22.build 完全同一算法 ----
    def fp_of(ks):
        out = np.full(dim, np.nan, np.float32)
        val = np.zeros(dim, bool)
        if not ks:
            return out, val
        VV = np.full((len(ks), nseg, 3), np.nan, np.float32)
        for gi, ix in enumerate(groups):
            w = FN[np.ix_(ks, ix)]
            c = w.sum(1)
            s = np.nansum(F[np.ix_(ks, ix)] * w[:, :, None], axis=1)
            ok = c >= MIN_PX
            VV[ok, gi] = s[ok] / c[ok, None]
        for gi in range(nseg):
            v = VV[:, gi, :]
            ok = np.isfinite(v[:, 0])
            if ok.any():
                out[3 * gi:3 * gi + 3] = np.median(v[ok], 0)
                val[3 * gi:3 * gi + 3] = True
        return out, val

    segs = []
    for tid, ss in assign.items():
        for si, s in enumerate(ss):
            f0, f1, who = int(s['f0']), int(s['f1']), int(s['who'])
            ks = [row[(f, tid)] for f in range(f0, f1 + 1) if (f, tid) in row]
            fp, val = fp_of(ks)
            segs.append(dict(tid=tid, si=si, f0=f0, f1=f1, who=who, n=len(ks),
                             fp=fp, val=val))
    usable = [s for s in segs if s['who'] >= 0 and s['n'] >= MIN_SEG]
    print('段 %d；其中进质心的（有名、≥%d 帧）%d' % (len(segs), MIN_SEG, len(usable)))

    # ---- 每人质心（段指纹平均） ----
    people = sorted({s['who'] for s in usable})
    cent = {}
    cent_val = {}
    for p in people:
        arr = [s['fp'] for s in usable if s['who'] == p]
        vv = [s['val'] for s in usable if s['who'] == p]
        A = np.vstack(arr)
        V = np.vstack(vv)
        c = np.full(dim, np.nan)
        cv = np.zeros(dim, bool)
        for j in range(dim):
            ok = V[:, j] & np.isfinite(A[:, j])
            if ok.any():
                c[j] = A[ok, j].mean()
                cv[j] = True
        cent[p] = c; cent_val[p] = cv
        print('  质心 %-4s 段 %3d' % (names[p], len(arr)))

    def dist(u, vu, v, vv):
        m = vu & vv & np.isfinite(u) & np.isfinite(v)
        k = int(m.sum())
        if k < max(2, min(8, dim)):
            return np.nan, k
        d = float(np.sqrt((((u[m] - v[m]) ** 2) * W[m]).sum() * dim / k))
        return d, k

    def nearest_cent(fp, val):
        ds = sorted((dist(fp, val, cent[p], cent_val[p])[0], p) for p in people)
        ds = [(d, p) for d, p in ds if np.isfinite(d)]
        return ds

    def nearest_seg(fp, val, exclude=None):
        best = {}
        for s in usable:
            if exclude is not None and s is exclude:
                continue
            dd, _ = dist(fp, val, s['fp'], s['val'])
            if np.isfinite(dd):
                if s['who'] not in best or dd < best[s['who']][0]:
                    best[s['who']] = (dd, s)
        return sorted((v[0], p, v[1]) for p, v in best.items())

    # ---- 1) 段与质心复核 ----
    mism = []
    seg_rows = []
    for s in usable:
        ds = nearest_cent(s['fp'], s['val'])
        if not ds:
            continue
        d0, p0 = ds[0]
        d1 = ds[1][0] if len(ds) > 1 else np.nan
        seg_rows.append((s, p0, d0, d1))
        if p0 != s['who']:
            mism.append((s, p0, d0, d1))
    print('段与质心不一致：%d / %d' % (len(mism), len(seg_rows)))
    for s, p0, d0, d1 in mism:
        print('  #%d %s %s~%s → 指纹像 %s（%.2f，次近 %.2f）'
              % (s['tid'], names[s['who']], tstr(s['f0']), tstr(s['f1']), names[p0], d0, d1))

    # ---- 2) 按段自助法复核质心最近邻这一层 ----
    rng = np.random.default_rng(20261210)
    hit = tot = 0
    for _ in range(opt['boot']):
        bag_cent = {}
        bag_val = {}
        oob = {}
        for p in people:
            idx = [i for i, s in enumerate(usable) if s['who'] == p]
            pick = rng.integers(0, len(idx), len(idx))
            bag = set(idx[i] for i in pick)
            oob[p] = [i for i in idx if i not in bag]
            A = np.vstack([usable[i]['fp'] for i in bag])
            V = np.vstack([usable[i]['val'] for i in bag])
            c = np.full(dim, np.nan); cv = np.zeros(dim, bool)
            for j in range(dim):
                ok = V[:, j] & np.isfinite(A[:, j])
                if ok.any():
                    c[j] = A[ok, j].mean(); cv[j] = True
            bag_cent[p] = c; bag_val[p] = cv
        for p in people:
            for i in oob[p]:
                s = usable[i]
                best = (np.inf, None)
                for q in people:
                    dd, _ = dist(s['fp'], s['val'], bag_cent[q], bag_val[q])
                    if np.isfinite(dd) and dd < best[0]:
                        best = (dd, q)
                if best[1] is not None:
                    tot += 1
                    hit += int(best[1] == p)
    agree = (hit / float(tot)) if tot else float('nan')
    print('按段自助法：%d 次袋外判定，与迁移名字一致 %.1f%%' % (tot, 100 * agree))

    # ---- 3) 未归帧建议 ----
    sugg = []
    for (f, tid), k in sorted(row.items()):
        who = None
        for s in segs:
            if s['tid'] == tid and s['f0'] <= f <= s['f1']:
                who = s['who']; break
        if who is None or who >= 0:
            continue
        fp, val = fp_of([k])
        ds = nearest_cent(fp, val)
        if not ds:
            sugg.append((f, tid, None, np.nan, np.nan, False))
            continue
        d0, p0 = ds[0]
        d1 = ds[1][0] if len(ds) > 1 else np.nan
        sugg.append((f, tid, p0, d0, d1, d0 < TH))
    print('未归帧 %d 个，指纹过阈值 %d 个'
          % (len(sugg), sum(1 for x in sugg if x[5])))

    # ---- 4) 同帧双号质检 ----
    by_frame = {}
    for s in segs:
        if s['who'] < 0:
            continue
        for f in range(s['f0'], s['f1'] + 1):
            by_frame.setdefault(f, {}).setdefault(s['who'], []).append(s['tid'])
    pairs = []
    for f, m in by_frame.items():
        for p, tids in m.items():
            if len(tids) < 2:
                continue
            for a in range(len(tids)):
                for b in range(a + 1, len(tids)):
                    ka = row.get((f, tids[a])); kb = row.get((f, tids[b]))
                    if ka is None or kb is None:
                        continue
                    fa, va = fp_of([ka]); fb, vb = fp_of([kb])
                    dd, _ = dist(fa, va, fb, vb)
                    pairs.append((f, p, tids[a], tids[b], dd))
    good = [x for x in pairs if np.isfinite(x[4]) and x[4] < TH]
    bad = [x for x in pairs if np.isfinite(x[4]) and x[4] >= TH]
    print('同帧同人多号：%d 对；像同一人 %.0f 对，像不同人 %d 对'
          % (len(pairs), len(good), len(bad)))

    # ---- 5) 页面提示图标：未归 / 新框 / 同一号内身份切换 / 指纹与人标不同 ----
    who_at = {}
    for s in segs:
        for f in range(s['f0'], s['f1'] + 1):
            who_at[(s['tid'], f)] = s['who']

    new_set = set()
    if os.path.isfile(opt['old_track']):
        ot = json.load(open(opt['old_track'], encoding='utf-8'))
        old_keys = {}
        for r in ot.get('rows') or []:
            f = int(round(float(r['t']) * FPS))
            old_keys.setdefault(f, set()).update(
                bkey(d['bbox']) for d in (r.get('dets') or []) if d.get('bbox'))
        for r in tr.get('rows') or []:
            f = int(round(float(r['t']) * FPS))
            for d in (r.get('dets') or []):
                if d.get('bbox') and bkey(d['bbox']) not in old_keys.get(f, set()):
                    new_set.add((int(d['id']), f))
    else:
        print('旧轨迹不存在，无法区分「新框」：%s' % opt['old_track'])

    bug = {}
    for tid, ss in assign.items():
        named = [s for s in ss if s['who'] >= 0]
        if len({s['who'] for s in named}) <= 1:
            continue
        cnt = Counter()
        for s in named:
            cnt[s['who']] += s['f1'] - s['f0'] + 1
        main = cnt.most_common(1)[0][0]
        for s in named:
            if s['who'] == main:
                continue
            for f in range(s['f0'], s['f1'] + 1):
                bug[(tid, f)] = {'main': names[main], 'who': names[s['who']]}

    diff = {}
    for s, p0, d0, d1 in mism:
        for f in range(s['f0'], s['f1'] + 1):
            diff[(s['tid'], f)] = {'who': names[p0],
                                   'd': round(float(d0), 2) if np.isfinite(d0) else None}

    smap = {(tid, f): (p0, d0, d1, ok) for f, tid, p0, d0, d1, ok in sugg}
    frames = {}
    for r in tr.get('rows') or []:
        f = int(round(float(r['t']) * FPS))
        for d in (r.get('dets') or []):
            tid = int(d['id'])
            rec = {}
            if (tid, f) in new_set:
                rec['n'] = 1
            if who_at.get((tid, f), -1) < 0:
                rec['u'] = 1
            if (tid, f) in bug:
                rec['b'] = bug[(tid, f)]
            if (tid, f) in diff:
                rec['d'] = diff[(tid, f)]
            if (tid, f) in smap:
                p0, d0, d1, ok = smap[(tid, f)]
                rec['s'] = {'who': names[int(p0)] if p0 is not None else '',
                            'd': round(float(d0), 2) if np.isfinite(d0) else None,
                            'ok': 1 if ok else 0}
            if rec:
                frames['%d:%d' % (tid, f)] = rec

    flag_doc = dict(schema=1, variant='ylp640_256',
                    generated=time.strftime('%Y-%m-%d %H:%M:%S'),
                    n_unlabeled=sum(1 for v in frames.values() if v.get('u')),
                    n_new=sum(1 for v in frames.values() if v.get('n')),
                    n_bug=sum(1 for v in frames.values() if v.get('b')),
                    n_diff=sum(1 for v in frames.values() if v.get('d')),
                    frames=frames)
    fp = Path(opt['flags'])
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text(json.dumps(flag_doc, ensure_ascii=False, separators=(',', ':')),
                  encoding='utf-8')
    print('提示图标：未归 %d / 新框 %d / 同号换人 %d / 指纹不同 %d → %s'
          % (flag_doc['n_unlabeled'], flag_doc['n_new'], flag_doc['n_bug'],
             flag_doc['n_diff'], fp))

    # ---- 写报告 ----
    L = []
    L.append('# 身份标注体检报告')
    L.append('')
    L.append('生成时间 %s。' % time.strftime('%Y-%m-%d %H:%M:%S'))
    L.append('指纹为 22 段 (L,a,b) 共 66 维。')
    L.append('距离为白化欧氏距离，阈值 %.2f。' % TH)
    L.append('阈值只在本场馆标定过，跨场馆需重扫。')
    L.append('')
    L.append('## 覆盖')
    L.append('')
    L.append('轨迹检测-帧 %d 个，人标覆盖 %d 个。'
             % (int(tr.get('n_det') or 0), sum(s['n'] for s in segs)))
    L.append('有名字且段长 ≥%d 帧的段 %d 个。' % (MIN_SEG, len(usable)))
    L.append('未归检测-帧 %d 个。' % len(sugg))
    L.append('')
    L.append('## 段与质心复核')
    L.append('')
    L.append('不一致 %d 段，共 %d 段。' % (len(mism), len(seg_rows)))
    if mism:
        L.append('')
        L.append('| 追踪号 | 人标名字 | 时间 | 指纹最近 | 距离 | 次近 |')
        L.append('|---|---|---|---|---|---|')
        for s, p0, d0, d1 in mism:
            L.append('| %d | %s | %s~%s | %s | %.2f | %.2f |'
                     % (s['tid'], names[s['who']], tstr(s['f0']), tstr(s['f1']),
                        names[p0], d0, d1))
    L.append('')
    L.append('## 质心这一层是否可靠')
    L.append('')
    L.append('按段自助法 %d 轮，袋外判定 %d 次。' % (opt['boot'], tot))
    L.append('与迁移名字一致 %.1f%%。' % (100 * agree))
    if np.isfinite(agree) and agree < 0.95:
        L.append('一致率不足 95%，质心最近邻不可靠。')
        L.append('改用「与每人所有段比距离取最小」。')
    else:
        L.append('一致率不低于 95%，质心最近邻可作为体检参考。')
    L.append('')
    L.append('## 重点号 #10 / #12 / #19 的短段')
    L.append('')
    L.append('这三个号是旧追踪算法把两个人串进了一个号（bug）。')
    L.append('短段不满足 20 帧，只给逐段指纹建议。')
    L.append('下表只给逐段指纹建议，不写回人标。')
    L.append('')
    L.append('| 追踪号 | 人标名字 | 时间 | 帧数 | 指纹最近 | 距离 | 次近 | 过阈值 |')
    L.append('|---|---|---|---|---|---|---|---|')
    for s in segs:
        if s['tid'] not in (10, 12, 19) or s['who'] < 0 or s['n'] >= MIN_SEG:
            continue
        ds = nearest_cent(s['fp'], s['val'])
        p0 = ds[0][1] if ds else None
        d0 = ds[0][0] if ds else np.nan
        d1 = ds[1][0] if len(ds) > 1 else np.nan
        L.append('| %d | %s | %s~%s | %d | %s | %.2f | %.2f | %s |'
                 % (s['tid'], names[s['who']], tstr(s['f0']), tstr(s['f1']), s['n'],
                    names[p0] if p0 is not None else '无', d0, d1,
                    '是' if np.isfinite(d0) and d0 < TH else '否'))
    L.append('')
    L.append('## 未归帧建议')
    L.append('')
    L.append('仅建议，不写回人标。')
    L.append('')
    L.append('| 时间 | 追踪号 | 像谁 | 距离 | 次近 | 是否过阈值 |')
    L.append('|---|---|---|---|---|---|')
    for f, tid, p0, d0, d1, ok in sugg:
        L.append('| %s | %d | %s | %.2f | %.2f | %s |'
                 % (tstr(f), tid, names[p0] if p0 is not None else '无',
                    d0, d1, '是' if ok else '否'))
    L.append('')
    L.append('## 同帧双号质检')
    L.append('')
    L.append('同一帧里两个追踪号都归同一人，共 %d 对。' % len(pairs))
    L.append('像同一人（距离小于阈值）%d 对。' % len(good))
    L.append('像不同人（距离不小于阈值）%d 对。' % len(bad))
    if bad:
        L.append('')
        L.append('距离最大的 10 对：')
        L.append('')
        L.append('| 时间 | 人 | 号A | 号B | 距离 |')
        L.append('|---|---|---|---|---|')
        for f, p, a, b, dd in sorted(bad, key=lambda x: -x[4])[:10]:
            L.append('| %s | %s | %d | %d | %.2f |' % (tstr(f), names[p], a, b, dd))
    L.append('')
    rp = Path(opt['report'])
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text('\n'.join(L) + '\n', encoding='utf-8')
    print('报告：%s' % rp)
    return 0


if __name__ == '__main__':
    sys.exit(main())
