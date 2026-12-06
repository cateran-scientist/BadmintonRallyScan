"""v3 脚点对追踪编号的影响：旧口径(v2) vs 新口径(v3)，各再叠一层 ±3 按ID平滑。

只读 pose_exp_results.json；复用 §18.1 的追踪复刻（_t_fix_occ.track，包含度 0.20）。
"""
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_server as A
import _t_gap_story as S
import _t_fix_occ as F

W, H = 1920.0, 1080.0


def old_foot(b, kp):
    """v2（§17.7）归一化坐标。"""
    tx = (b[0] + b[2]) / 2.0
    if kp:
        xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
        if len(xs) >= 2:
            tx = sum(xs) / len(xs)
    ys = []
    if kp:
        for ai, ki in ((15, 14), (16, 13)):
            if ai >= len(kp) or ki >= len(kp):
                continue
            a, k = kp[ai], kp[ki]
            if a[2] < 0.2 or k[2] < 0.2:
                continue
            if not (a[1] > k[1]):
                continue
            ys.append(a[1] + A.FOOT_K * (a[1] - k[1]))
    if len(ys) == 2:
        ty = (ys[0] + ys[1]) / 2.0
    elif len(ys) == 1:
        ty = ys[0]
    else:
        ty = b[3]
    return tx, ty


def new_foot(b, kp):
    """v3（§27）归一化坐标，直接调生产代码。"""
    bb = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
    kk = [[q[0] * W, q[1] * H, q[2]] for q in kp] if kp else None
    x, y = A._foot_point(bb, kk)
    return x / W, y / H


def smooth_by_id(tracks, Hg, K=3):
    """前端 smoothTracksById 的 Python 复刻（按 ID、居中三角权、断帧不跨）。
    平滑 ix/iy（归一化图像坐标），再投影回地面米制，与前端「平滑后画轨迹」等价。"""
    WT = [K + 1 - abs(k) for k in range(-K, K + 1)]
    by = {}
    for i, (t, cur) in enumerate(tracks):
        for tid, it in (cur or []):
            by.setdefault(tid, {})[i] = (it['ix'], it['iy'])
    out = []
    for i, (t, cur) in enumerate(tracks):
        nc = []
        for tid, it in (cur or []):
            m = by[tid]
            sx = sy = sw = 0.0
            for k in range(-K, K + 1):
                q = m.get(i + k)
                if not q:
                    continue
                w = WT[k + K]
                sx += q[0] * w
                sy += q[1] * w
                sw += w
            nx, ny = (sx / sw, sy / sw) if sw > 0 else (it['ix'], it['iy'])
            q2 = S.proj(Hg, nx * W, ny * H)
            d = dict(it)
            d['ix'], d['iy'] = nx, ny
            if q2 is not None and all(map(math.isfinite, q2)):
                d['f'] = q2
            nc.append((tid, d))
        out.append((t, nc))
    return out


def run(rows, Hg, footfn):
    orig = S.measure

    def measure(p, Hg2):
        b, kp = p['bbox'], p.get('kpts')
        fx, fy = footfn(b, kp)
        q = S.proj(Hg2, fx * W, fy * H)
        if q is None or not all(map(math.isfinite, q)):
            return None
        if q[0] < -12 or q[0] > 18 or q[1] < -12 or q[1] > 26:
            return None
        return dict(f=q, w=(b[2] - b[0]) * W, h=(b[3] - b[1]) * H,
                    ix=fx, iy=fy, score=p.get('score', float('nan')), p=p)

    S.measure = measure
    try:
        out, _nid = F.track(rows, Hg, 0.20, {})
        return out
    finally:
        S.measure = orig


def stats(tracks):
    life = {}
    for t, cur in tracks:
        for tid, it in (cur or []):
            life[tid] = life.get(tid, 0) + 1
    return len(life), (max(life.values()) if life else 0)


def jitter(tracks):
    """相邻帧同一 ID 的地面位移（米）。"""
    v = []
    for i in range(len(tracks) - 1):
        pa = {tid: it for tid, it in (tracks[i][1] or [])}
        for tid, it in (tracks[i + 1][1] or []):
            q = pa.get(tid)
            if q:
                v.append(math.hypot(it['f'][0] - q['f'][0], it['f'][1] - q['f'][1]))
    return np.array(v) if v else np.array([0.0])


def main():
    d = json.load(open('pose_exp_results.json', encoding='utf-8'))
    import rally_stream as rs
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)

    print('%-10s %-14s %6s %8s %8s %8s' %
          ('变体', '脚点口径', 'ID数', '最长', '抖动中位', 'p95'))
    for key, rows in d['people'].items():
        for nm, fn in (('v2 旧', old_foot), ('v3 新', new_foot)):
            tr = run(rows, Hg, fn)
            nid, longest = stats(tr)
            j = jitter(tr)
            print('%-10s %-14s %6d %8d %8.4f %8.4f'
                  % (key, nm, nid, longest, np.median(j), np.percentile(j, 95)))
            tr2 = smooth_by_id(tr, Hg, 3)
            nid2, longest2 = stats(tr2)
            j2 = jitter(tr2)
            print('%-10s %-14s %6d %8d %8.4f %8.4f'
                  % (key, nm + ' +平滑±3', nid2, longest2, np.median(j2), np.percentile(j2, 95)))


if __name__ == '__main__':
    main()
