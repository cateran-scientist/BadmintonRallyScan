"""三件事，一份 170 s 数据算完：

① 二次 vs 三次：内插（取中心点）权重是否相同；外推（预测下一帧）差多少。
② 平滑权重的形状有没有根据：三角 / 二项式 / 均匀 / SG，各自的有效平均帧数与实测效果。
③ 按追踪器 ID 做因果修正（用户提的链条）：抖动、滞后、与离线居中平滑的偏差。

只读 pose_exp_results.json，不改生产代码。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs      # noqa: E402
import _t_gap_story as S       # noqa: E402
import _t_foot_smooth as FS    # noqa: E402
import _t_foot_poly as P       # noqa: E402


# ---------------- 拟合权重 ----------------
def fit_w(K, order, at=0.0):
    """窗口 x=-K..K，拟合 order 次多项式，返回 at 处的权重（长度 2K+1）。"""
    x = np.arange(-K, K + 1, dtype=float)
    A = np.vander(x, order + 1, increasing=True)
    c = np.array([at ** p for p in range(order + 1)], dtype=float)
    return c @ np.linalg.pinv(A)


def enbw(w):
    """等效平均帧数：对白噪声，输出方差 = σ²·Σw²，等效于平均了 1/Σw² 个样本。"""
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    return 1.0 / float(np.sum(w ** 2))


def pascal(n):
    row = [1.0]
    for _ in range(n - 1):
        row = [1.0] + [row[k] + row[k + 1] for k in range(len(row) - 1)] + [1.0]
    return np.array(row)


def kern_vec(v, K):
    return {k: float(v[k + K]) for k in range(-K, K + 1)}


def feet_table(rows, link, kern):
    nfr = len(rows)
    out = [[None] * len(rows[i][1] or []) for i in range(nfr)]
    for i in range(nfr):
        for j in range(len(rows[i][1] or [])):
            b2, kp2 = P.smooth_with(rows, link, i, j, kern)
            out[i][j] = FS.foot_of(b2, kp2)
    return out


def raw_table(rows):
    return [[FS.foot_of(p['bbox'], p['kpts']) for p in (row[1] or [])] for row in rows]


def jitter(rows, link, feet, Hg):
    vals = []
    for i in range(len(rows) - 1):
        for a, b in link[i]:
            fa = FS.ground(Hg, *feet[i][a])
            fb = FS.ground(Hg, *feet[i + 1][b])
            if fa is None or fb is None:
                continue
            vals.append(math.hypot(fb[0] - fa[0], fb[1] - fa[1]))
    return np.array(vals)


def track_stats(rows, Hg, feet):
    out, nid = P.run(rows, Hg, feet)
    life = {}
    for _, cur in out:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
    return nid, max(life.values())


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    link = FS.build_links(rows)
    nfr = len(rows)

    # ================= ① 二次 vs 三次 =================
    print('=== ① 二次 vs 三次（同一窗口，逐项权重）===')
    for K in (2, 3):
        w2, w3 = fit_w(K, 2), fit_w(K, 3)
        w2x, w3x = fit_w(K, 2, 1.0), fit_w(K, 3, 1.0)
        print('  窗口 ±%d（%d 点）' % (K, 2 * K + 1))
        print('    取中心   二次 %s' % np.array2string(w2, precision=4, suppress_small=True))
        print('             三次 %s   逐项最大差 %.1e' % (np.array2string(w3, precision=4, suppress_small=True),
                                                     np.abs(w2 - w3).max()))
        print('    外推 1帧 二次 %s' % np.array2string(w2x, precision=4, suppress_small=True))
        print('             三次 %s   逐项最大差 %.4f' % (np.array2string(w3x, precision=4, suppress_small=True),
                                                     np.abs(w2x - w3x).max()))

    # 真实数据：外推 1 帧的误差（用 7 个历史帧预测当前帧）
    nxt = {}
    for i in range(nfr - 1):
        for a, b in link[i]:
            nxt.setdefault((i, a), []).append((i + 1, b))
    prev = {}
    for i in range(nfr - 1):
        for a, b in link[i]:
            prev.setdefault((i + 1, b), []).append((i, a))
    chains = []
    for st in [k for k in nxt if k not in prev]:
        ch, cur = [st], st
        while cur in nxt and len(nxt[cur]) == 1:
            cur = nxt[cur][0]
            if cur in ch:
                break
            ch.append(cur)
        if len(ch) >= 8:
            chains.append(ch)

    e2, e3 = [], []
    for ch in chains:
        pts = []
        ok = True
        for (i, j) in ch:
            g = FS.ground(Hg, *FS.foot_of(rows[i][1][j]['bbox'], rows[i][1][j]['kpts']))
            if g is None:
                ok = False
                break
            pts.append(g)
        if not ok:
            continue
        Pg = np.array(pts)
        for t in range(7, len(Pg)):
            seg = Pg[t - 7:t]
            e2.append(math.hypot(*(fit_w(3, 2, 1.0) @ seg - Pg[t])))
            e3.append(math.hypot(*(fit_w(3, 3, 1.0) @ seg - Pg[t])))
    print('\n  真实数据外推 1 帧（%d 条链 / %d 次）：' % (len(chains), len(e2)))
    print('    二次 RMSE %.4f m  中位 %.4f m' % (math.sqrt(np.mean(np.square(e2))), np.median(e2)))
    print('    三次 RMSE %.4f m  中位 %.4f m' % (math.sqrt(np.mean(np.square(e3))), np.median(e3)))
    print('    三次比二次 %+.1f%%' % (100 * (math.sqrt(np.mean(np.square(e3))) /
                                        math.sqrt(np.mean(np.square(e2))) - 1)))

    # ================= ② 权重形状 =================
    print('\n=== ② 权重形状：有效平均帧数（ENBW）与实测 ===')
    kerns = [
        ('三角 ±2', 2, {k: 3 - abs(k) for k in range(-2, 3)}),
        ('三角 ±3', 3, {k: 4 - abs(k) for k in range(-3, 4)}),
        ('二项 ±2', 2, kern_vec(pascal(5), 2)),
        ('二项 ±3', 3, kern_vec(pascal(7), 3)),
        ('均匀 ±2', 2, {k: 1.0 for k in range(-2, 3)}),
        ('均匀 ±3', 3, {k: 1.0 for k in range(-3, 4)}),
        ('SG  ±3 二次', 3, P.sg_kernel(3, 2)),
        ('SG  ±3 三次', 3, P.sg_kernel(3, 3)),
    ]
    feet = {'raw': raw_table(rows)}
    print('  %-10s %6s  %-34s %7s %7s %7s %6s %7s'
          % ('核', 'ENBW', '归一化权重（左→右）', '中位', 'p95', 'p99', 'ID数', '最长'))
    for nm, K, kern in kerns:
        w = np.array([kern[k] for k in range(-K, K + 1)], dtype=float)
        feet[nm] = feet_table(rows, link, kern)
        v = jitter(rows, link, feet[nm], Hg)
        nid, life = track_stats(rows, Hg, feet[nm])
        ws = ' '.join('%.3f' % (x / w.sum()) for x in w)
        print('  %-10s %6.2f  %-34s %7.4f %7.4f %7.4f %6d %7d'
              % (nm, enbw(w), ws, np.median(v), np.percentile(v, 95),
                 np.percentile(v, 99), nid, life))
    v = jitter(rows, link, feet['raw'], Hg)
    nid, life = track_stats(rows, Hg, feet['raw'])
    print('  %-10s %6s  %-34s %7.4f %7.4f %7.4f %6d %7d'
          % ('不平滑', '-', '（原始观测）', np.median(v), np.percentile(v, 95),
             np.percentile(v, 99), nid, life))

    # ================= ③ 按 ID 修正 =================
    print('\n=== ③ 按追踪器 ID 修正（原始脚点定 ID → 按 ID 平滑输出）===')
    out, nid = P.run(rows, Hg, feet['raw'])
    pos = {}
    for i, row in enumerate(rows):
        for j, p in enumerate(row[1] or []):
            pos[id(p)] = (i, j)
    series = {}
    for i, (_, cur) in enumerate(out):
        for tid, it in cur:
            g = FS.ground(Hg, it['ix'], it['iy'])
            if g is None:
                continue
            series.setdefault(tid, []).append((i, g[0], g[1], id(it['p'])))

    def ema(alpha):
        corr = {}
        for tid, lst in series.items():
            prev = None
            for (i, x, y, _) in sorted(lst):
                if prev is None or i - prev[2] > 1:
                    cx, cy = x, y
                else:
                    cx = prev[0] + alpha * (x - prev[0])
                    cy = prev[1] + alpha * (y - prev[1])
                corr[(i, tid)] = (cx, cy)
                prev = (cx, cy, i)
        return corr

    def center(K):
        corr = {}
        for tid, lst in series.items():
            idx = {i: (x, y) for (i, x, y, _) in lst}
            for i in idx:
                sx = sy = sw = 0.0
                for dk in range(-K, K + 1):
                    if (i + dk) in idx:
                        w = K + 1 - abs(dk)
                        sx += idx[i + dk][0] * w
                        sy += idx[i + dk][1] * w
                        sw += w
                corr[(i, tid)] = (sx / sw, sy / sw)
        return corr

    def stats(corr, name):
        byid = {}
        for (i, tid), v in corr.items():
            byid.setdefault(tid, []).append((i, v))
        jv, lag, dev, dtri = [], [], [], []
        for tid, lst in series.items():
            lst = sorted(lst)
            for a, b in zip(lst, lst[1:]):
                if b[0] - a[0] != 1:
                    continue
                ca, cb = corr[(a[0], tid)], corr[(b[0], tid)]
                jv.append(math.hypot(cb[0] - ca[0], cb[1] - ca[1]))
                mx, my = b[1] - a[1], b[2] - a[2]
                n = math.hypot(mx, my)
                if n >= 0.01:
                    ux, uy = mx / n, my / n
                    lag.append(-((cb[0] - b[1]) * ux + (cb[1] - b[2]) * uy))
            for (i, x, y, pid) in lst:
                cx, cy = corr[(i, tid)]
                dev.append(math.hypot(cx - x, cy - y))
                ii, jj = pos[pid]
                g = FS.ground(Hg, *feet['三角 ±3'][ii][jj])
                if g is not None:
                    dtri.append(math.hypot(cx - g[0], cy - g[1]))
        jv, lag, dev, dtri = map(np.array, (jv, lag, dev, dtri))
        print('  %-18s 抖动中位 %.4f p95 %.4f | 滞后中位 %+.4f m | 偏离原始中位 %.4f | 偏离离线±3 中位 %.4f p95 %.4f'
              % (name, np.median(jv), np.percentile(jv, 95), np.median(lag),
                 np.median(dev), np.median(dtri), np.percentile(dtri, 95)))

    raw_corr = {(i, tid): (x, y) for tid, lst in series.items() for (i, x, y, _) in lst}
    stats(raw_corr, '原始（不平滑）')
    stats(center(3), '按 ID 居中 ±3')
    stats(center(2), '按 ID 居中 ±2')
    stats(ema(0.35), '按 ID 因果 EMA .35')
    stats(ema(0.50), '按 ID 因果 EMA .50')
    stats(ema(0.20), '按 ID 因果 EMA .20')

    # 把按 ID 居中平滑的结果再喂一次追踪器，看 ID 会不会变少
    feet_idc = [[None] * len(rows[i][1] or []) for i in range(nfr)]
    for tid, lst in series.items():
        for (i, x, y, pid) in lst:
            ii, jj = pos[pid]
            feet_idc[ii][jj] = (x, y)
    for i in range(nfr):
        for j in range(len(rows[i][1] or [])):
            if feet_idc[i][j] is None:
                feet_idc[i][j] = feet['raw'][i][j]
    nid2, life2 = track_stats(rows, Hg, feet_idc)
    print('\n  把「按 ID 居中 ±3」的结果再喂一遍追踪器：ID %d / 最长 %d' % (nid2, life2))


if __name__ == '__main__':
    main()
