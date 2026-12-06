"""补充量化（只读 pose_exp_results.json）：
A) 脚点 y 的来源 vs 帧间抖动 —— 抖动到底来自「用关键点」还是来自「1.46 倍外推」。
B) 如果把卡尔曼后验直接当脚点输出：能平多少、滞后多大。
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

K = 0.46


def foot_variant(p, src):
    """src: box（旧）/ ankle（踝不外推）/ sole（§17.7 脚底）"""
    b, kp = p['bbox'], p['kpts']
    tx = (b[0] + b[2]) / 2.0
    xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
    if len(xs) >= 2:
        tx = sum(xs) / len(xs)
    if src == 'box':
        return tx, b[3]
    ys = []
    for ai, ki in ((15, 14), (16, 13)):
        a, kn = kp[ai], kp[ki]
        if a[2] < 0.2 or kn[2] < 0.2 or not (a[1] > kn[1]):
            continue
        ys.append(a[1] if src == 'ankle' else a[1] + K * (a[1] - kn[1]))
    ty = (ys[0] + ys[1]) / 2.0 if len(ys) == 2 else (ys[0] if len(ys) == 1 else b[3])
    return tx, ty


def part_a(rows, Hg, link):
    nfr = len(rows)
    print('=== A) 脚点 y 的来源 vs 帧间地面位移（米/帧）===')
    print('%-12s %8s %8s %8s %10s' % ('y 来源', '中位', 'p95', 'p99', '>0.45门'))
    for src, nm in (('box', '框底（旧）'), ('ankle', '踝（不外推）'), ('sole', '脚底（1.46 外推）')):
        vals, gate = [], 0
        for i in range(nfr - 1):
            for a, b in link[i]:
                fa = FS.ground(Hg, *foot_variant(rows[i][1][a], src))
                fb = FS.ground(Hg, *foot_variant(rows[i + 1][1][b], src))
                if fa is None or fb is None:
                    continue
                dd = math.hypot(fb[0] - fa[0], fb[1] - fa[1])
                vals.append(dd)
                gate += dd > 0.45
        v = np.array(vals)
        print('%-12s %8.4f %8.4f %8.4f %10d'
              % (nm, np.median(v), np.percentile(v, 95), np.percentile(v, 99), gate))


def part_b(rows, Hg):
    det_order = [(i, j) for i, row in enumerate(rows) for j in range(len(row[1] or []))]
    cnt = {'n': 0, 'tag': 0, 'cur': 0}
    log = []                       # (frame, tag, posterior_p, 观测z)

    orig_new, orig_upd, orig_meas = S.kf_new, S.kf_update, S.measure

    def measure(p, Hg2):
        b = p['bbox']
        fx, fy = FS.foot_of(b, p['kpts'])
        q = S.proj(Hg2, fx * S.W, fy * S.H)
        cnt['cur'] = det_order[cnt['n']][0]
        cnt['n'] += 1
        if q is None or not all(map(math.isfinite, q)):
            return None
        if q[0] < -12 or q[0] > 18 or q[1] < -12 or q[1] > 26:
            return None
        return dict(f=q, w=(b[2] - b[0]) * S.W, h=(b[3] - b[1]) * S.H,
                    ix=fx, iy=fy, score=p.get('score', float('nan')), p=p)

    def kf_new(x, y):
        kf = orig_new(x, y)
        cnt['tag'] += 1
        kf['tag'] = cnt['tag']
        return kf

    def kf_update(kf, y, Ss):
        # y 是新息 (z - 预测)，不是观测；观测 = 预测 + 新息（必须在 update 之前取预测）
        z = (kf['p'][0] + y[0], kf['p'][1] + y[1])
        orig_upd(kf, y, Ss)
        log.append((cnt['cur'], kf['tag'], (kf['p'][0], kf['p'][1]),
                    (kf['p'][0] - z[0], kf['p'][1] - z[1])))

    S.kf_new, S.kf_update, S.measure = kf_new, kf_update, measure
    try:
        out, nid = F.track(rows, Hg, 0.20, {})
    finally:
        S.kf_new, S.kf_update, S.measure = orig_new, orig_upd, orig_meas

    # 后验帧间抖动（只取同一轨迹相邻帧都有更新的）
    bytag = {}
    for fi, tg, p, d in log:
        bytag.setdefault(tg, []).append((fi, p, d))
    steps = []
    for tg, lst in bytag.items():
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[0] == 1:
                steps.append(math.hypot(b[1][0] - a[1][0], b[1][1] - a[1][1]))
    v = np.array(steps)
    print('\n=== B) 卡尔曼后验直接当脚点输出 ===')
    print('后验帧间位移（相邻帧）：中位 %.4f  p95 %.4f  p99 %.4f  >0.45门 %d  （n=%d）'
          % (np.median(v), np.percentile(v, 95), np.percentile(v, 99), int((v > 0.45).sum()), len(v)))

    # 滞后：观测 - 后验 在运动方向上的投影（正 = 后验落后）
    lags, dist, gaps_all = [], [], []
    for tg, lst in bytag.items():
        for a, b in zip(lst, lst[1:]):
            if b[0] - a[0] != 1:
                continue
            d = b[2]
            dd = math.hypot(*d)
            gaps_all.append(dd)
            mv = (b[1][0] - a[1][0], b[1][1] - a[1][1])
            n = math.hypot(*mv)
            if n < 0.02 or dd > 1.0:          # 只算正常跟住的帧，排除重连时几米的假值
                continue
            ux, uy = mv[0] / n, mv[1] / n
            lags.append(-(d[0] * ux + d[1] * uy))
            dist.append(n)
    lv = np.array(lags)
    dv = np.array(dist)
    gv = np.array(gaps_all)
    print('后验与观测的距离 |z-p|：中位 %.3f m  p90 %.3f m  p99 %.3f m  （n=%d，含重连帧）'
          % (np.median(gv), np.percentile(gv, 90), np.percentile(gv, 99), len(gv)))
    if len(lv):
        print('后验落后观测（沿运动方向，只算 |z-p|<1 m）：中位 %+.3f m  p10 %+.3f  p90 %+.3f  （n=%d）'
              % (np.median(lv), np.percentile(lv, 10), np.percentile(lv, 90), len(lv)))
        print('同期真实单帧位移：中位 %.3f m  p90 %.3f m' % (np.median(dv), np.percentile(dv, 90)))
        print('换算成速度 3 m/s 时的滞后时间：%.0f ms' % (1000 * np.median(lv) / 3.0))
    else:
        print('（没有 |z-p|<1 m 的连续更新帧 → 后验从来没贴近过观测，说明滤波极慢）')


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    link = FS.build_links(rows)
    part_a(rows, Hg, link)
    part_b(rows, Hg)


if __name__ == '__main__':
    main()
