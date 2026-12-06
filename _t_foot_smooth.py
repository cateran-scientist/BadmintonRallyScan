"""脚点抖动归因 + 「平滑能不能救回追踪」的定量实验（只读 pose_exp_results.json，不改生产代码）。

要回答三个问题：
1) 现在的卡尔曼到底有没有作用在画出来的脚点上？（读代码已知：没有，只用于匹配排序）
2) 新脚点比旧脚点抖多少，抖动从哪来？（踝/膝外推的噪声放大倍数）
3) 如果对脚点做平滑（居中零相位 / 因果 EMA），抖动和 ID 数各能回到什么水平？

口径与生产一致：trackRows 的忠实复刻在 _t_fix_occ.track（匈牙利 + 常加速度卡尔曼 + 包含度遮挡判据）。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402
import _t_gap_story as S    # noqa: E402
import _t_fix_occ as F      # noqa: E402

K = 0.46


# ---------------- 脚点（§17.7 三步） ----------------
def foot_of(bbox, kp, k=K):
    tx = (bbox[0] + bbox[2]) / 2.0
    if kp:
        xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
        if len(xs) >= 2:
            tx = sum(xs) / len(xs)
    ys = []
    if kp:
        for ai, ki in ((15, 14), (16, 13)):
            if ai >= len(kp) or ki >= len(kp):
                continue
            a, kn = kp[ai], kp[ki]
            if a[2] < 0.2 or kn[2] < 0.2:
                continue
            if not (a[1] > kn[1]):
                continue
            ys.append(a[1] + k * (a[1] - kn[1]))
    ty = (ys[0] + ys[1]) / 2.0 if len(ys) == 2 else (ys[0] if len(ys) == 1 else bbox[3])
    return tx, ty


def ground(Hg, x, y):
    q = S.proj(Hg, x * S.W, y * S.H)
    if q is None or not all(map(math.isfinite, q)):
        return None
    return q


# ---------------- 跨帧配对（平滑和抖动统计都要用） ----------------
def bctr(b):
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def match_pairs(A, B, maxd=0.05):
    cand = []
    for i, a in enumerate(A):
        ba = a['bbox']
        ca = bctr(ba)
        ha = ba[3] - ba[1]
        for j, b in enumerate(B):
            bb = b['bbox']
            hb = bb[3] - bb[1]
            if not (0.6 <= (hb + 1e-6) / (ha + 1e-6) <= 1.7):
                continue
            cb = bctr(bb)
            d = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
            if d <= maxd:
                cand.append((d, i, j))
    cand.sort()
    ui, uj = set(), set()
    out = []
    for d, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        out.append((i, j))
    return out


def build_links(rows):
    """link[i] = [(i 里的下标, i+1 里的下标), ...]"""
    link = []
    for i in range(len(rows) - 1):
        link.append(match_pairs(rows[i][1] or [], rows[i + 1][1] or []))
    return link


def chain_of(i, j, link, span):
    """从 (i, j) 出发向两侧走 span 帧，返回 [(dk, person)]，dk 是相对偏移。"""
    res = [(0, i, j)]
    ci, cj = i, j
    for dk in range(1, span + 1):
        k = ci + dk - 1
        if k >= len(link):
            break
        nxt = [b for a, b in link[k] if a == cj]
        if not nxt:
            break
        cj = nxt[0]
        res.append((dk, ci + dk, cj))
    ci, cj = i, j
    for dk in range(1, span + 1):
        k = ci - dk
        if k < 0:
            break
        prv = [a for a, b in link[k] if b == cj]
        if not prv:
            break
        cj = prv[0]
        res.append((-dk, k, cj))
    return res


def smooth_person(rows, link, i, j, span):
    """居中三角权平滑关键点与框（与 index.html 的 smoothKpts 同权：K+1-|k|）。"""
    wt = {k: span + 1 - abs(k) for k in range(-span, span + 1)}
    sx = np.zeros(17)
    sy = np.zeros(17)
    sw = np.zeros(17)
    bx = np.zeros(4)
    bw = 0.0
    for dk, ii, jj in chain_of(i, j, link, span):
        p = rows[ii][1][jj]
        b = p['bbox']
        w = wt[dk]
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
    kp2 = []
    for t in range(17):
        kp2.append([sx[t] / sw[t], sy[t] / sw[t], 1.0] if sw[t] > 1e-9 else [0.0, 0.0, 0.0])
    b2 = list(bx / bw)
    return b2, kp2


# ---------------- 主实验 ----------------
def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    nfr = len(rows)
    print('帧数 %d' % nfr)

    link = build_links(rows)

    # ---- 逐帧逐人算各变体的脚点（归一化坐标） ----
    names = ['old', 'raw', 'c2', 'c3', 'ema']
    feet = {n: [] for n in names}          # feet[n][i] = {j: (x, y)}
    for i, row in enumerate(rows):
        for n in names:
            feet[n].append({})
    ema_state = {}                          # (起点 key) -> 上一帧脚点

    # 因果 EMA：沿 link 链传递，链断就重置
    prev_map = {}                           # i -> {j: (x,y)}
    for i, row in enumerate(rows):
        boxes = row[1] or []
        # 先算 raw
        for j, p in enumerate(boxes):
            feet['raw'][i][j] = foot_of(p['bbox'], p['kpts'])
            feet['old'][i][j] = (foot_of(p['bbox'], p['kpts'])[0], p['bbox'][3])
        # EMA（α=0.35，约 2.3 帧群延迟 ≈ 78 ms）
        alpha = 0.35
        cur = {}
        for j in range(len(boxes)):
            prev = None
            if i > 0:
                for a, b in link[i - 1]:
                    if b == j:
                        prev = prev_map.get(a)
                        break
            z = feet['raw'][i][j]
            cur[j] = z if prev is None else (alpha * z[0] + (1 - alpha) * prev[0],
                                             alpha * z[1] + (1 - alpha) * prev[1])
            feet['ema'][i][j] = cur[j]
        prev_map = cur
        # 居中平滑 ±2 / ±3
        for j in range(len(boxes)):
            for span, nm in ((2, 'c2'), (3, 'c3')):
                b2, kp2 = smooth_person(rows, link, i, j, span)
                feet[nm][i][j] = foot_of(b2, kp2)

    # ---- 指标 1：帧间地面位移（抖动） ----
    def jitter(nm, static_only=False, static_set=None):
        vals = []
        for i in range(nfr - 1):
            for a, b in link[i]:
                fa = ground(Hg, *feet[nm][i][a])
                fb = ground(Hg, *feet[nm][i + 1][b])
                if fa is None or fb is None:
                    continue
                if static_only and (i, a) not in static_set:
                    continue
                vals.append(math.hypot(fb[0] - fa[0], fb[1] - fa[1]))
        v = np.array(vals)
        return len(v), float(np.median(v)), float(np.percentile(v, 95)), float(np.percentile(v, 99))

    # 静止样本：raw 脚点在前后 ±2 帧都离当前帧 < 0.05 m（人没动）
    static_set = set()
    for i in range(nfr):
        for j in range(len(rows[i][1] or [])):
            f0 = ground(Hg, *feet['raw'][i][j])
            if f0 is None:
                continue
            ok = True
            n = 0
            for dk in (-2, -1, 1, 2):
                ii = i + dk
                if ii < 0 or ii >= nfr:
                    continue
                k0, k1 = (i, ii) if ii > i else (ii, i)
                hit = None
                for a, b in link[k0]:
                    if (dk > 0 and a == j) or (dk < 0 and b == j):
                        hit = b if dk > 0 else a
                        break
                if hit is None:
                    ok = False
                    break
                f1 = ground(Hg, *feet['raw'][ii][hit])
                if f1 is None:
                    ok = False
                    break
                n += 1
                if math.hypot(f1[0] - f0[0], f1[1] - f0[1]) >= 0.05:
                    ok = False
                    break
            if ok and n >= 3:
                static_set.add((i, j))

    print('\n=== 帧间地面位移（米/帧） ===')
    print('%-6s %7s %8s %8s %8s %8s' % ('变体', '对数', '中位', 'p95', 'p99', '>0.45门'))
    for nm in names:
        n, md, p95, p99 = jitter(nm)
        cnt = 0
        for i in range(nfr - 1):
            for a, b in link[i]:
                fa = ground(Hg, *feet[nm][i][a])
                fb = ground(Hg, *feet[nm][i + 1][b])
                if fa and fb and math.hypot(fb[0] - fa[0], fb[1] - fa[1]) > 0.45:
                    cnt += 1
        print('%-6s %7d %8.4f %8.4f %8.4f %8d' % (nm, n, md, p95, p99, cnt))

    print('\n=== 静止样本（人没动）===')
    print('%-6s %7s %8s %8s' % ('变体', '对数', '中位', 'p95'))
    for nm in names:
        n, md, p95, p99 = jitter(nm, True, static_set)
        print('%-6s %7d %8.4f %8.4f' % (nm, n, md, p95))

    # ---- 指标 2：把每个变体喂给追踪器，看 ID 数 ----
    print('\n=== 追踪结果（_t_fix_occ.track 忠实复刻，包含度 0.20）===')
    print('%-6s %7s %10s %10s %8s' % ('变体', 'ID 数', '最长轨迹', '≤5帧', '总检测'))
    for nm in names:
        idx = {id(p): feet[nm][i][j]
               for i, row in enumerate(rows)
               for j, p in enumerate(row[1] or [])}
        orig = S.measure

        def measure(p, Hg2, _idx=idx, _orig=orig):
            b = p['bbox']
            fx, fy = _idx[id(p)]
            q = S.proj(Hg2, fx * S.W, fy * S.H)
            if q is None or not all(map(math.isfinite, q)):
                return None
            if q[0] < -12 or q[0] > 18 or q[1] < -12 or q[1] > 26:
                return None
            return dict(f=q, w=(b[2] - b[0]) * S.W, h=(b[3] - b[1]) * S.H,
                        ix=fx, iy=fy, score=p.get('score', float('nan')), p=p)
        S.measure = measure
        try:
            out, nid = F.track(rows, Hg, 0.20, {})
        finally:
            S.measure = orig
        life = {}
        ndet = 0
        for t, cur in out:
            for tid, it in cur:
                life[tid] = life.get(tid, 0) + 1
                ndet += 1
        short = sum(1 for v in life.values() if v <= 5)
        print('%-6s %7d %10d %10d %8d' % (nm, nid, max(life.values()), short, ndet))


if __name__ == '__main__':
    main()
