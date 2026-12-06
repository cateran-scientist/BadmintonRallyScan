"""窗口长度实验：7 / 15 / 31 点（±3 / ±7 / ±15 帧），二次 vs 三次，以及失真代价。

用户质疑「7 帧太少，二次三次区别不明显，扩到 30 帧」。本脚本回答三件事：
A. 取中心点时，二次和三次在 K=3/7/15 上是否仍然逐位相同（代数性质，与 K 无关）。
B. 外推 1 帧时，二次 vs 三次在各窗口下的误差。
C. 窗口放大到 31 点后：抖动、ID 数、以及「把真实运动也压掉多少」（按速度分组的位置偏差）。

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
from _t_foot_kern import fit_w, enbw, pascal, kern_vec, feet_table, raw_table, jitter, track_stats  # noqa: E402


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    link = FS.build_links(rows)
    nfr = len(rows)
    fps = 30.0

    # ---------- A. 中心取值 ----------
    print('=== A. 取中心点：二次 vs 三次，窗口放大后是否仍相同 ===')
    for K in (3, 7, 15):
        w2, w3 = fit_w(K, 2), fit_w(K, 3)
        print('  ±%-2d（%2d 点）  逐项最大差 %.2e   中心权重 二次 %.4f / 三次 %.4f'
              % (K, 2 * K + 1, np.abs(w2 - w3).max(), w2[K], w3[K]))

    # ---------- B. 外推 ----------
    print('\n=== B. 外推 1 帧（用过去 2K+1 帧预测当前帧）===')
    nxt, prev = {}, {}
    for i in range(nfr - 1):
        for a, b in link[i]:
            nxt.setdefault((i, a), []).append((i + 1, b))
            prev.setdefault((i + 1, b), []).append((i, a))
    chains = []
    for st in [k for k in nxt if k not in prev]:
        ch, cur = [st], st
        while cur in nxt and len(nxt[cur]) == 1:
            cur = nxt[cur][0]
            if cur in ch:
                break
            ch.append(cur)
        if len(ch) >= 32:
            chains.append(ch)
    Pg = []
    for ch in chains:
        pts, ok = [], True
        for (i, j) in ch:
            g = FS.ground(Hg, *FS.foot_of(rows[i][1][j]['bbox'], rows[i][1][j]['kpts']))
            if g is None:
                ok = False
                break
            pts.append(g)
        if ok:
            Pg.append(np.array(pts))
    print('  可用链 %d 条' % len(Pg))
    print('  %-6s %10s %10s %8s' % ('窗口', '二次 RMSE', '三次 RMSE', '三次差'))
    for K in (3, 7, 15):
        e2, e3 = [], []
        for arr in Pg:
            for t in range(2 * K + 1, len(arr)):
                seg = arr[t - 2 * K - 1:t]
                e2.append(math.hypot(*(fit_w(K, 2, 1.0) @ seg - arr[t])))
                e3.append(math.hypot(*(fit_w(K, 3, 1.0) @ seg - arr[t])))
        r2 = math.sqrt(np.mean(np.square(e2)))
        r3 = math.sqrt(np.mean(np.square(e3)))
        print('  ±%-5d %9.4f m %9.4f m %+7.1f%%' % (K, r2, r3, 100 * (r3 / r2 - 1)))

    # ---------- C. 窗口长度 ----------
    print('\n=== C. 窗口长度：抖动 / ID / 失真 ===')
    raw = raw_table(rows)
    # 原始单帧位移，用于分组
    print('  %-14s %6s %8s %8s %7s %7s %9s %9s %9s'
          % ('核', 'ENBW', '抖动中位', 'p95', 'ID数', '最长', '慢速偏差', '中速偏差', '快速偏差'))
    for K in (3, 7, 15):
        kerns = [
            ('均匀 ±%d' % K, {k: 1.0 for k in range(-K, K + 1)}),
            ('三角 ±%d' % K, {k: K + 1 - abs(k) for k in range(-K, K + 1)}),
            ('SG   ±%d' % K, P.sg_kernel(K, 2)),
        ]
        for nm, kern in kerns:
            feet = feet_table(rows, link, kern)
            v = jitter(rows, link, feet, Hg)
            nid, life = track_stats(rows, Hg, feet)
            dev = {'s': [], 'm': [], 'f': []}
            for i in range(K, nfr - K):
                for a, b in link[i]:
                    fa = FS.ground(Hg, *raw[i][a])
                    fb = FS.ground(Hg, *raw[i + 1][b])
                    f2 = FS.ground(Hg, *feet[i][a])
                    if fa is None or fb is None or f2 is None:
                        continue
                    step = math.hypot(fb[0] - fa[0], fb[1] - fa[1])
                    dd = math.hypot(f2[0] - fa[0], f2[1] - fa[1])
                    dev['s' if step < 0.05 else ('m' if step < 0.15 else 'f')].append(dd)
            w = np.array([kern[k] for k in range(-K, K + 1)], float)
            print('  %-14s %6.2f %8.4f %8.4f %7d %7d %8.3f %8.3f %8.3f'
                  % (nm, enbw(w), np.median(v), np.percentile(v, 95), nid, life,
                     np.median(dev['s']) if dev['s'] else float('nan'),
                     np.median(dev['m']) if dev['m'] else float('nan'),
                     np.median(dev['f']) if dev['f'] else float('nan')))
    print('  注：偏差 = |滤波值 − 原始值|（米）；慢速 <0.05 m/帧、中速 0.05–0.15、快速 >0.15（约 4.5 m/s）')

    # ---------- D. 截止频率（文献经验公式） ----------
    print('\n=== D. 各窗口的等效截止频率（f_c ≈ 0.44/(2K+1)·fps，SG 经验式）===')
    for K in (3, 7, 15):
        print('  ±%-2d（%2d 点）  f_c ≈ %.2f Hz' % (K, 2 * K + 1, 0.44 / (2 * K + 1) * fps))
    print('  参考：人快走 ~1 Hz、跑步 ~1.5 Hz、急停变向 2–3 Hz')


if __name__ == '__main__':
    main()
