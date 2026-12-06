"""多项式平滑对比：二次（order 2）vs 三次（order 3），外加三角权基线（170 s 实测）。

用户问「三角权是不是就是二次多项式、用三次是不是更合理」。
事实：三角权不是多项式拟合；而居中对称窗口上，二次和三次的最小二乘拟合在中心点的
权重完全相同（奇次项关于中心反对称，取不到中心值）。本脚本用数据把这件事验一遍。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs    # noqa: E402
import _t_gap_story as S     # noqa: E402
import _t_fix_occ as F       # noqa: E402
import _t_foot_smooth as FS  # noqa: E402


def sg_kernel(K, order):
    x = np.arange(-K, K + 1, dtype=float)
    A = np.vander(x, order + 1, increasing=True)
    w = np.linalg.pinv(A)[0]
    return {int(x[k]): float(w[k]) for k in range(len(x))}


def tri_kernel(K):
    return {k: float(K + 1 - abs(k)) / (K + 1) ** 2 for k in range(-K, K + 1)}


def smooth_with(rows, link, i, j, kern):
    span = max(abs(k) for k in kern)
    sx = np.zeros(17)
    sy = np.zeros(17)
    sw = np.zeros(17)
    bx = np.zeros(4)
    bw = 0.0
    for dk, ii, jj in FS.chain_of(i, j, link, span):
        w = kern.get(dk)
        if w is None:
            continue
        p = rows[ii][1][jj]
        b = p['bbox']
        for q in range(4):
            bx[q] += b[q] * w
        bw += w
        kp = p['kpts']
        for t in range(min(17, len(kp))):
            c = kp[t][2]
            if not (c > 0.02):
                continue
            sx[t] += kp[t][0] * c * w
            sy[t] += kp[t][1] * c * w
            sw[t] += c * w
    p0 = rows[i][1][j]
    kp0 = p0['kpts']
    kp2 = []
    for t in range(17):
        if abs(sw[t]) > 0.10 and t < len(kp0):
            kp2.append([sx[t] / sw[t], sy[t] / sw[t], 1.0])
        elif t < len(kp0):
            kp2.append(list(kp0[t]))
        else:
            kp2.append([0.0, 0.0, 0.0])
    b2 = list(bx / bw) if abs(bw) > 0.10 else list(p0['bbox'])
    return b2, kp2


def run(rows, Hg, foot_at):
    """foot_at: foot_at[i][j] -> (x, y)。按帧号查表，不用 id()，避免对象地址复用的假差。"""
    det_order = [(i, j) for i, row in enumerate(rows) for j in range(len(row[1] or []))]
    cnt = {'n': 0}

    def measure(p, Hg2):
        i, j = det_order[cnt['n']]
        cnt['n'] += 1
        b = p['bbox']
        fx, fy = foot_at[i][j]
        q = S.proj(Hg2, fx * S.W, fy * S.H)
        if q is None or not all(map(math.isfinite, q)):
            return None
        if q[0] < -12 or q[0] > 18 or q[1] < -12 or q[1] > 26:
            return None
        return dict(f=q, w=(b[2] - b[0]) * S.W, h=(b[3] - b[1]) * S.H,
                    ix=fx, iy=fy, score=p.get('score', float('nan')), p=p)
    orig = S.measure
    S.measure = measure
    try:
        return F.track(rows, Hg, 0.20, {})
    finally:
        S.measure = orig


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    link = FS.build_links(rows)
    nfr = len(rows)

    print('=== 核权重（居中对称窗口）===')
    for K in (2, 3):
        for od in (2, 3):
            w = sg_kernel(K, od)
            print('  SG 次数 %d，±%d：%s' % (od, K, ' '.join('%+.4f' % w[k] for k in sorted(w))))
        print('  三角权 ±%d：  %s' % (K, ' '.join('%+.4f' % tri_kernel(K)[k] for k in sorted(tri_kernel(K)))))
        a, b = sg_kernel(K, 2), sg_kernel(K, 3)
        print('  二次 vs 三次 最大系数差 %.2e\n' % max(abs(a[k] - b[k]) for k in a))

    variants = [('raw', None), ('tri2', tri_kernel(2)), ('tri3', tri_kernel(3)),
                ('sg2_w2', sg_kernel(2, 2)), ('sg3_w2', sg_kernel(2, 3)),
                ('sg2_w3', sg_kernel(3, 2)), ('sg3_w3', sg_kernel(3, 3))]

    feet = {}
    for nm, kern in variants:
        fm = []
        for i in range(nfr):
            col = []
            for j, p in enumerate(rows[i][1] or []):
                if kern is None:
                    col.append(FS.foot_of(p['bbox'], p['kpts']))
                else:
                    b2, kp2 = smooth_with(rows, link, i, j, kern)
                    col.append(FS.foot_of(b2, kp2))
            fm.append(col)
        feet[nm] = fm

    print('=== 脚点差异：二次 vs 三次（同一窗口，逐框 18845 个）===')
    for K, a, b in ((2, 'sg2_w2', 'sg3_w2'), (3, 'sg2_w3', 'sg3_w3')):
        mx = 0.0
        nd = 0
        for i in range(nfr):
            for j in range(len(feet[a][i])):
                d0 = math.hypot(feet[a][i][j][0] - feet[b][i][j][0],
                                feet[a][i][j][1] - feet[b][i][j][1])
                mx = max(mx, d0)
                nd += d0 > 1e-9
        print('  ±%d：不同框 %d 个，最大差 %.3e 归一化（%.3f px @640）' % (K, nd, mx, mx * 640))

    print('\n=== 170 s 实测（同一套追踪，包含度 0.20）===')
    print('%-6s %8s %8s %8s %8s %7s %9s' %
          ('变体', '中位', 'p95', 'p99', '>0.45门', 'ID 数', '最长轨迹'))
    for nm, _k in variants:
        fm = feet[nm]
        vals, gate = [], 0
        for i in range(nfr - 1):
            for a, b in link[i]:
                fa = FS.ground(Hg, *fm[i][a])
                fb = FS.ground(Hg, *fm[i + 1][b])
                if fa is None or fb is None:
                    continue
                dd = math.hypot(fb[0] - fa[0], fb[1] - fa[1])
                vals.append(dd)
                gate += dd > 0.45
        v = np.array(vals)
        out, nid = run(rows, Hg, fm)
        life = {}
        for t, cur in out:
            for tid, it in cur:
                life[tid] = life.get(tid, 0) + 1
        print('%-6s %8.4f %8.4f %8.4f %8d %7d %9d'
              % (nm, np.median(v), np.percentile(v, 95), np.percentile(v, 99),
                 gate, nid, max(life.values())))


if __name__ == '__main__':
    main()
