# -*- coding: utf-8 -*-
"""按「新轨迹」枚举样本，落 144 细带 (L,a,b) 指纹缓存（2026-12-10）。

与 _t_fine_cache.py 的区别：
  旧脚本按 chroma_lab3 缓存里的旧编号（45 号）枚举，重跑追踪后大面积匹配不上。
  这里直接枚举 annot 项目新轨迹里的每个「检测-帧」，不依赖任何旧编号。

复用：
  给 --reuse 时，先按「帧 + 框坐标」把新检测对到旧轨迹的检测上，
  旧指纹缓存里已有的行直接抄过来；只有对不上的才重新解码计算。
  2026-12-10 实测：18,586 个新检测里 18,544 个可直接复用，只有 42 个要算。

几何与旧脚本完全一致（直接 import _t_fine_cache.fine_vals）：
  躯干 24 条 + 大腿/小腿各侧 24 条 + 脚各侧 12 条 = 144 细带；
  段内全部像素，不与人形掩膜求交。

输出：<项目>/cache/fine_seg_new_<变体>.npz
  F    (N,144,3) 每细带 LAB 均值（已去 128 偏移）
  FN   (N,144)   每细带像素数
  QC   (N,3)     框高、框宽、有效细带数
  done (N,)
  meta (N,2)     [帧号, 追踪号]
  bbox (N,4)     归一化框

用法：
  python _t_idlab_fine_new.py
  python _t_idlab_fine_new.py --reuse P:\\tracknet\\sig\\fine_seg_ylp640_256.npz
  python _t_idlab_fine_new.py --track <轨迹> --old-track <旧轨迹> --video <视频> --out <npz>
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import _t_fine_cache as FC

BASE = Path(r'P:\guoxi\SynologyDrive\Desktop\badminton')
TB = BASE / 'annot.tnproj'
NEW_TRACK = TB / 'pose' / 'pose_tracks_va031819a_ylp640_256.json'
OLD_TRACK = BASE / '人物标记' / '轨迹' / 'pose_tracks_30号18555_当前.json'
VIDEO = Path(r'P:\tracknet\annot.mp4')
OUT = TB / 'cache' / 'fine_seg_new_va031819a_ylp640_256.npz'
FPS = 30


def parse(argv):
    o = dict(track=str(NEW_TRACK), old_track=str(OLD_TRACK), video=str(VIDEO),
             out=str(OUT), reuse='')
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('--track', '--old-track', '--video', '--out', '--reuse'):
            o[a[2:].replace('-', '_')] = argv[i + 1]
            i += 2
        else:
            raise SystemExit('未知参数：%s' % a)
    return o


def bkey(b):
    return ','.join('%.6f' % float(x) for x in b)


def drow(track):
    """帧号 -> [(追踪号, bbox)]"""
    out = {}
    for r in track.get('rows') or []:
        f = int(round(float(r['t']) * FPS))
        lst = []
        for d in (r.get('dets') or []):
            bb = d.get('bbox')
            if bb and len(bb) >= 4:
                lst.append((int(d['id']), bb))
        out[f] = lst
    return out


def compute_sample(lab_full, e):
    bb = e['bbox']
    bw = (bb[2] - bb[0]) * FC.VW
    bh = (bb[3] - bb[1]) * FC.VH
    cx, cy = (bb[0] + bb[2]) / 2 * FC.VW, (bb[1] + bb[3]) / 2 * FC.VH
    side = max(bw, bh) * 1.25
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(FC.VW, cx + side / 2)); y1 = int(min(FC.VH, cy + side / 2))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, None
    lab = lab_full[y0:y1, x0:x1]
    ch, cw = lab.shape[:2]
    return FC.fine_vals(lab, e, x0, y0, cw, ch)


def main():
    opt = parse(sys.argv[1:])
    tr = json.load(open(opt['track'], encoding='utf-8'))
    new_by_f = drow(tr)
    full = {}
    for r in tr.get('rows') or []:
        f = int(round(float(r['t']) * FPS))
        full[f] = {int(d['id']): d for d in (r.get('dets') or [])
                   if d.get('bbox') and len(d['bbox']) >= 4}
    dets = [(f, tid, bb) for f, lst in sorted(new_by_f.items()) for tid, bb in lst]
    n_want = len(dets)
    print('轨迹：%s（%d 帧，%d 检测）' % (opt['track'], len(new_by_f), n_want))

    F = np.full((n_want, FC.NF, 3), np.nan, np.float32)
    FN = np.zeros((n_want, FC.NF), np.int32)
    QC = np.zeros((n_want, 3), np.float32)
    done = np.zeros(n_want, bool)
    META = np.zeros((n_want, 2), np.int32)
    BB = np.zeros((n_want, 4), np.float32)
    for k, (f, tid, bb) in enumerate(dets):
        META[k] = (f, tid)
        BB[k] = [float(x) for x in bb[:4]]

    n_reuse = 0
    need = []
    if opt['reuse'] and os.path.isfile(opt['reuse']) and os.path.isfile(opt['old_track']):
        z = np.load(opt['reuse'])
        F0, FN0, DONE0, M0 = z['f'], z['fn'], z['done'], z['meta']
        row0 = {(int(M0[i][0]), int(M0[i][1])): i for i in range(len(M0))}
        ot = json.load(open(opt['old_track'], encoding='utf-8'))
        old_tid = {}
        for r in ot.get('rows') or []:
            f = int(round(float(r['t']) * FPS))
            for d in (r.get('dets') or []):
                bb = d.get('bbox')
                if bb and len(bb) >= 4:
                    old_tid[(f, bkey(bb))] = int(d['id'])
        for k, (f, tid, bb) in enumerate(dets):
            oid = old_tid.get((f, bkey(bb)))
            r = row0.get((f, oid)) if oid is not None else None
            if r is not None and bool(DONE0[r]):
                F[k] = F0[r]; FN[k] = FN0[r]; QC[k] = z['qc'][r]
                done[k] = True
                n_reuse += 1
            else:
                need.append(k)
        print('复用旧指纹 %d 个；需要重算 %d 个' % (n_reuse, len(need)))
    else:
        need = list(range(n_want))

    cap = cv2.VideoCapture(opt['video'])
    if not cap.isOpened():
        print('打不开视频：%s' % opt['video'])
        return 2
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    print('原片 %d×%d' % (vw, vh))

    t0 = time.time()
    # 需要重算的按帧归组；复用路径用逐帧 seek，全新路径顺序解码
    by_f = {}
    for k in need:
        by_f.setdefault(int(META[k][0]), []).append(k)
    order = sorted(by_f)
    if n_reuse and order:
        for n, f in enumerate(order):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, fr = cap.read()
            if not ok or fr is None:
                continue
            lab_full = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
            for k in by_f[f]:
                e = full.get(f, {}).get(int(META[k][1]))
                if e is None:
                    continue
                v, c = compute_sample(lab_full, e)
                if v is None:
                    continue
                F[k] = v; FN[k] = c
                QC[k] = [(e['bbox'][3] - e['bbox'][1]) * FC.VH,
                         (e['bbox'][2] - e['bbox'][0]) * FC.VW,
                         float(int((c >= FC.MIN_PX).sum()))]
                done[k] = True
            if n % 10 == 0:
                print('  帧 %d / %d，样本 %d，%.0f s'
                      % (f, order[-1], int(done.sum()), time.time() - t0), flush=True)
    else:
        fi = -1
        max_f = order[-1] if order else -1
        while True:
            fi += 1
            if fi > max_f:
                break
            ok = cap.grab()
            if not ok:
                break
            if fi not in by_f:
                continue
            ok, fr = cap.retrieve()
            if not ok or fr is None:
                continue
            lab_full = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
            for k in by_f[fi]:
                e = full.get(fi, {}).get(int(META[k][1]))
                if e is None:
                    continue
                v, c = compute_sample(lab_full, e)
                if v is None:
                    continue
                F[k] = v; FN[k] = c
                QC[k] = [(e['bbox'][3] - e['bbox'][1]) * FC.VH,
                         (e['bbox'][2] - e['bbox'][0]) * FC.VW,
                         float(int((c >= FC.MIN_PX).sum()))]
                done[k] = True
            if fi % 500 == 0:
                print('  帧 %d / 样本 %d / %.0f s' % (fi, int(done.sum()), time.time() - t0), flush=True)
    cap.release()

    os.makedirs(os.path.dirname(opt['out']), exist_ok=True)
    np.savez_compressed(opt['out'], f=F, fn=FN, qc=QC, done=done, meta=META, bbox=BB,
                        fnames=np.array(FC.FNAMES), nf_t=FC.NF_T, nf_l=FC.NF_L,
                        nf_f=FC.NF_F, var=tr.get('variant') or '')
    print('已写 %s：样本 %d / 应做 %d / 有效 %d（复用 %d + 新算 %d），用时 %.0f s'
          % (opt['out'], len(META), n_want, int(done.sum()), n_reuse,
             int(done.sum()) - n_reuse, time.time() - t0))
    q = QC[done]
    if len(q):
        print('框高中位 %d、框宽中位 %d、有效细带中位 %d/%d'
              % (np.median(q[:, 0]), np.median(q[:, 1]), np.median(q[:, 2]), FC.NF))
    return 0


if __name__ == '__main__':
    sys.exit(main())
