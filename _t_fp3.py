"""指纹 v8：按「墓碑真实场景」测——参考窗口就取消失前 0.9 秒，候选取 25 帧之后。

v7 的协议太苛刻（参考=前半段、候选=后半段，中间隔几十秒，光照/姿态/位置全变了）。
墓碑重连实际只隔 1~2 秒，所以参考窗口应取「断轨前那 0.9 秒」。

三种参考指纹：
  win_avg   窗口内所有帧（score≥0.4）的平均  ← 用户口述的做法
  win_best  窗口内得分最高的那一帧
  win_last  窗口内最后一帧（哪怕是低分帧）
比较：同一人（同一 ID、跨 25 帧）/ 不同人（同一时刻、不同 ID 的窗口 vs 该帧单帧）
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
CACHE = ROOT / 'sig' / 'strip_cache.npz'


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def ang(v1, v2):
    if v1 is None or v2 is None:
        return None
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))))


def main():
    z = np.load(CACHE, allow_pickle=True)
    keys, vecs, scs = [], [], []
    for i, k in enumerate(z['keys']):
        t, tid = str(k).split('|')
        keys.append((float(t), int(tid)))
        vecs.append(z['v'][i])
        scs.append(float(z['s'][i]))
    print('竖线缓存 %d 个人帧' % len(keys))
    by_id = {}
    for k, s in zip(keys, scs):
        by_id.setdefault(k[1], []).append(k)
    for v in by_id.values():
        v.sort()
    by_t = {}
    for k in keys:
        by_t.setdefault(k[0], []).append(k)

    idx = {k: i for i, k in enumerate(keys)}
    one = lambda k: vecs[idx[k]]

    FPS = 30.0
    PRE = (0.1, 0.9)      # 参考窗口：断轨前 0.1~0.9 s
    GAP = 25              # 候选在 25 帧（0.83 s）之后

    def window(tid, tc):
        ks = [k for k in by_id.get(tid, [])
              if tc - PRE[1] - 1e-6 <= k[0] <= tc - PRE[0] + 1e-6]
        good = [k for k in ks if scs[idx[k]] >= 0.4]
        if len(good) < 4:
            return None
        return dict(win_avg=unit(np.mean([one(k) for k in good], axis=0)),
                    win_best=one(max(good, key=lambda k: scs[idx[k]])),
                    win_last=one(ks[-1]) if ks else None, n=len(good))

    times = sorted(set(round(k[0], 3) for k in keys))
    cand_frames = []
    for t in times[::3]:
        for tid in by_id:
            k = (t, tid)
            if k in idx and (round(t + GAP / FPS, 3), tid) in idx:
                cand_frames.append(k)
    print('候选帧 %d 个' % len(cand_frames))

    print('\n%-10s %7s %9s %9s %9s %9s %7s %8s' %
          ('参考指纹', 'n同', '同人中位', '同人p90', '异人中位', '异人p10', '裕度', '判定'))
    for tag in ('win_avg', 'win_best', 'win_last'):
        same, diff = [], []
        for (t, tid) in cand_frames:
            w = window(tid, t)
            if not w or w[tag] is None:
                continue
            q = one((round(t + GAP / FPS, 3), tid))
            r = ang(w[tag], q)
            if r is not None:
                same.append(r)
            # 同帧其他人：用他们也在此刻之前的窗口
            for (t2, tid2) in by_t.get(t, []):
                if tid2 == tid or tid2 not in by_id or len(by_id[tid2]) < 1000:
                    continue
                w2 = window(tid2, t)
                if not w2 or w2[tag] is None:
                    continue
                r2 = ang(w2[tag], q)     # 别人的指纹 vs 这个人的候选 ← 异人对
                if r2 is not None:
                    diff.append(r2)
        A = np.array(same); B = np.array(diff)
        if len(A) < 20 or len(B) < 20:
            print('%-10s 样本不足 %d/%d' % (tag, len(A), len(B))); continue
        m = np.percentile(B, 10) - np.percentile(A, 90)
        best = max(((min(float(np.mean(A <= th)), float(np.mean(B > th))), th)
                    for th in np.arange(8, 61, 1.0)))
        print('%-10s %7d %9.1f %9.1f %9.1f %9.1f %+8.1f %8s  阈值 %.0f°: %.0f%%/%.0f%%' %
              ({'win_avg': '窗口平均', 'win_best': '窗口最高分', 'win_last': '窗口最后一帧'}[tag],
               len(A), np.median(A), np.percentile(A, 90),
               np.median(B), np.percentile(B, 10), m,
               '分离' if m > 0 else '重叠', best[1],
               100 * float(np.mean(A <= best[1])), 100 * float(np.mean(B > best[1]))))


if __name__ == '__main__':
    main()
