"""指纹 v7：严格按真实用法比「全帧平均」与「单个高分帧」。

真实用法（墓碑重连）：
  参考指纹 = 这条轨迹历史累积（平均 / 某个高分帧）
  候选     = 新出现的一个检测框（单帧竖线）
所以测试必须「参考 vs 单帧」，不能「平均 vs 平均」——后者会把两人的个性一起抹平。

协议：
- 每条长轨迹按时间中位切成前/后两半；前半段（score ≥ 0.4）建指纹，后半段取单帧当候选。
- 同一人：指纹(id) vs 后半段随机单帧(id)。
- 不同人：指纹(id_i) vs 后半段随机单帧(id_j)（只取时间上大致同期的）。
- 两种指纹对比：A=全帧平均，B=得分最高的那一帧。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2                 # noqa: E402
import rally_stream as rs  # noqa: E402
import _t_gap_story as S   # noqa: E402

VW, VH = 1920, 1080
NB = 16
CACHE = ROOT / 'sig' / 'strip_cache.npz'


def strip(lab, x0, x1, y0, y1, n=NB, trim=0.12):
    x0 = max(0, int(round(x0))); x1 = min(VW - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(VH - 1, int(round(y1)))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    mx = int(round((x1 - x0) * trim))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, 1:3].astype(np.float32)
    prof = sub.mean(axis=1) - 128.0
    yi = np.linspace(0, prof.shape[0] - 1, n)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, prof.shape[0] - 1)
    fr = (yi - lo)[:, None]
    return (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32).reshape(-1)


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def ang(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))))


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    S.MAX_GAP_OCC = 30
    tracks, _ = S.track_rows(d['people']['ylp640'], Hg, -1, -1, verbose=False, gap_plain=8)
    by_t = {round(t, 3): {tid: info for tid, info in cur} for t, cur in tracks}
    life = {}
    for t, cur in tracks:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
    long_ids = sorted(i for i, v in life.items() if v > 1000)
    print('长轨迹 %s' % long_ids)

    want = set()
    for t, cur in tracks:
        for tid, _ in cur:
            if tid in long_ids:
                want.add(round(t, 3))
    for lo, hi in ((1.55, 1.72), (2.28, 2.42)):
        n = int(round(lo * 30))
        while n / 30.0 <= hi + 1e-9:
            want.add(round(n / 30.0, 3)); n += 1

    keys, vecs, scs = [], [], []
    if CACHE.exists() and '--rebuild' not in sys.argv:
        z = np.load(CACHE, allow_pickle=True)
        for i, k in enumerate(z['keys']):
            t, tid = str(k).split('|')
            keys.append((float(t), int(tid)))
            vecs.append(z['v'][i])
            scs.append(float(z['s'][i]))
        print('用缓存 %d 个人帧' % len(keys))
    else:
        cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = round(n / fps, 3)
            n += 1
            if t > 170.0:
                break
            if t not in want:
                continue
            lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
            for tid, info in by_t.get(t, {}).items():
                pp = info['p'] if 'p' in info else info
                b = pp['bbox']
                s = strip(lab, b[0] * VW, b[2] * VW, b[1] * VH, b[3] * VH)
                u = unit(s) if s is not None else None
                if u is not None:
                    keys.append((t, tid)); vecs.append(u)
                    scs.append(float(pp.get('score', float('nan'))))
        cap.release()
        V = np.array(vecs, dtype=np.float32)
        np.savez_compressed(CACHE, keys=np.array(['%s|%d' % k for k in keys], dtype=object),
                            v=V, s=np.array(scs, dtype=np.float32))
        print('取色 %d 个人帧（已缓存）' % len(keys))

    idx = {k: i for i, k in enumerate(keys)}
    by_id = {}
    for k, s in zip(keys, scs):
        by_id.setdefault(k[1], []).append(k)
    for v in by_id.values():
        v.sort()

    def one(k):
        return vecs[idx[k]]

    fut = {}
    for tid in long_ids:
        fs = by_id.get(tid, [])
        if len(fs) < 100:
            continue
        cut = len(fs) // 2
        early = [k for k in fs[:cut] if scs[idx[k]] >= 0.4]
        late = [k for k in fs[cut:] if scs[idx[k]] >= 0.4]
        if len(early) < 5 or len(late) < 20:
            continue
        best = max(early, key=lambda k: scs[idx[k]])
        fut[tid] = dict(early_avg=unit(np.mean([one(k) for k in early], axis=0)),
                        early_best=one(best), best_t=best[0], late=late,
                        n_early=len(early), best_score=scs[idx[best]])

    rng = np.random.default_rng(5)
    print('\n%-12s %8s %8s %8s %8s %7s %8s' %
          ('参考指纹', 'n同', '同人中位', '同人p90', '异人中位', '异人p10', '裕度'))
    for tag in ('early_avg', 'early_best'):
        same, diff = [], []
        for tid, f in fut.items():
            for k in rng.choice(len(f['late']), size=min(60, len(f['late'])), replace=False):
                r = ang(f[tag], one(f['late'][k]))
                if r is not None:
                    same.append(r)
        ids = sorted(fut)
        for i in range(len(ids)):
            for j in range(len(ids)):
                if i == j:
                    continue
                f = fut[ids[i]]
                for k in rng.choice(len(fut[ids[j]]['late']),
                                    size=min(40, len(fut[ids[j]]['late'])), replace=False):
                    r = ang(f[tag], one(fut[ids[j]]['late'][k]))
                    if r is not None:
                        diff.append(r)
        A, B = np.array(same), np.array(diff)
        m = np.percentile(B, 10) - np.percentile(A, 90)
        print('%-12s %8d %8.1f %8.1f %8.1f %8.1f %7s %+8.1f' %
              ('全帧平均' if tag == 'early_avg' else '单个最高分帧',
               len(A), np.median(A), np.percentile(A, 90),
               np.median(B), np.percentile(B, 10),
               '是' if m > 0 else '重叠', m))
        # 阈值命中
        best = max(((min(float(np.mean(A <= th)), float(np.mean(B > th))), th)
                    for th in np.arange(10, 61, 1.0)))
        print('     └ 最优阈值 %.0f°：同人过 %.0f%% / 异人拒 %.0f%%'
              % (best[1], 100 * float(np.mean(A <= best[1])),
                 100 * float(np.mean(B > best[1]))))

    print('\n各长轨迹：前半段可用帧数 / 最高分')
    for tid in sorted(fut):
        f = fut[tid]
        print('  #%-3d %4d 帧  最高分 %.2f @%.2fs' % (tid, f['n_early'], f['best_score'], f['best_t']))

    # 关键案例
    print('\n关键案例：#4 断轨前 vs #5@2.333')
    pre = [one((t, 4)) for (t, tid) in keys if tid == 4 and t <= 1.70 and scs[idx[(t, 4)]] >= 0.4] \
        if any(tid == 4 and t <= 1.70 for (t, tid) in keys) else []
    k5 = (2.333, 5)
    if pre and k5 in idx:
        avg4 = unit(np.mean(pre, axis=0))
        print('  前半段 %d 帧平均 ↔ #5 单帧：%.1f°' % (len(pre), ang(avg4, one(k5))))
        rows = []
        for tid, f in fut.items():
            r = ang(f['early_avg'], one(k5))
            if r is not None:
                rows.append((r, tid))
        rows.sort()
        print('  全帧平均横向：%s' % '  '.join('#%d %.0f°' % (i, r) for r, i in rows))


if __name__ == '__main__':
    main()
