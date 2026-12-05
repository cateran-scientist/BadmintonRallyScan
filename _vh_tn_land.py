# -*- coding: utf-8 -*-
"""从 TrackNet 球轨迹判定球落：
1) 清理漂移点（跳变/长间隔）
2) 切分成飞行段
3) 判定死球：球降到地面后静止（低速持续）或下降后长时间不可见
输出候选球落时刻，并与人工标注对比。"""
import sys

import numpy as np

LABELS = [0.48, 12.16, 15.86, 43.67, 45.56, 67.34, 72.63, 77.78,
          106.13, 110.93, 141.08, 144.68, 173.40]
FPS = 30.0


def load_csv(path, t_offset=0.0):
    xs, ys, vs = [], [], []
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            p = line.strip().split(',')
            if len(p) < 4:
                continue
            vs.append(int(p[1]))
            xs.append(float(p[2]))
            ys.append(float(p[3]))
    return np.array(xs), np.array(ys), np.array(vs), t_offset


def clean(xs, ys, vs, max_step=150, max_gap=6):
    """返回点列表 [(frame_idx, x, y)]，跳变处断开"""
    pts = []
    last = None
    segs = []
    cur = []
    for i in range(len(vs)):
        if vs[i] != 1:
            cur.append(None)  # 空帧占位
            continue
        x, y = xs[i], ys[i]
        if cur:
            prev = next((p for p in reversed(cur) if p is not None), None)
            if prev is not None:
                gap = i - prev[0]
                d = ((x - prev[1]) ** 2 + (y - prev[2]) ** 2) ** 0.5
                if gap > max_gap or d > max_step * gap:
                    segs.append(cur)
                    cur = []
        cur.append((i, x, y))
    if cur:
        segs.append(cur)
    out = []
    for s in segs:
        q = [p for p in s if p is not None]
        if len(q) >= 6:
            out.append(q)
    return out


def analyze_seg(seg, floor_y=640):
    """在一个飞行段里找球落：返回 (land_t, kind, detail)"""
    fr = np.array([p[0] for p in seg], float)
    x = np.array([p[1] for p in seg], float)
    y = np.array([p[2] for p in seg], float)
    t = fr / FPS
    vx = np.gradient(x)
    vy = np.gradient(y)
    sp = np.hypot(vx, vy)
    # 末尾低速且贴地
    k = max(3, int(len(seg) * 0.25))
    tail_sp = float(np.median(sp[-k:]))
    tail_y = float(np.median(y[-k:]))
    tail_t = float(t[-1])
    if tail_sp < 90 and tail_y > floor_y:
        # 找速度塌陷起点（进入静止）
        slow = sp < 90
        idx = None
        for i in range(len(seg) - 1, -1, -1):
            if not slow[i]:
                idx = i
                break
        t_land = t[idx] if idx is not None else t[0]
        return t_land, 'rest', (tail_sp, tail_y)
    # 末点仍在下降且较快 -> 落地后被遮挡
    if vy[-1] > 25 and sp[-1] > 120 and y[-1] > floor_y - 60:
        return float(t[-1]), 'vanish', (float(sp[-1]), float(y[-1]))
    return None


def candidates(csv, t_offset=0.0, floor_y=640):
    xs, ys, vs, _ = load_csv(csv, t_offset)
    segs = clean(xs, ys, vs)
    out = []
    for s in segs:
        r = analyze_seg(s, floor_y)
        if r:
            out.append((r[0] + t_offset, r[1], r[2], len(s)))
    out.sort()
    return out


def report(cands, labels=LABELS, tol=0.6):
    print('\n候选球落 %d 个' % len(cands))
    for c in cands:
        print('  %7.2f  %-6s  seg=%d' % (c[0], c[1], c[3]))
    print('\n人工标注匹配：')
    hit = 0
    for L in labels:
        near = [c for c in cands if abs(c[0] - L) <= tol]
        if near:
            hit += 1
            print('  %7.2f  ✓ %7.2f (%+.2fs)' % (L, near[0][0], near[0][0] - L))
        else:
            best = min(cands, key=lambda c: abs(c[0] - L), default=None)
            if best:
                print('  %7.2f  ✗ 最近 %7.2f (%+.2fs)' % (L, best[0], best[0] - L))
            else:
                print('  %7.2f  ✗ 无' % L)
    print('  ±%.1fs 命中 %d/%d = %.0f%%' % (tol, hit, len(labels), 100.0 * hit / len(labels)))


if __name__ == '__main__':
    if len(sys.argv) > 1:
        cands = candidates(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
        report(cands)
    else:
        print('clip 12.16:')
        report(candidates(r'P:\tracknet\_vh_land\pred_1216.csv', 9.0))
        print('\nclip 43.67:')
        report(candidates(r'P:\tracknet\_vh_land\pred_4367.csv', 40.5))
