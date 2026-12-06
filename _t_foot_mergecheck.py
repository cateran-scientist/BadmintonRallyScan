"""检查：居中平滑把 ID 从 118 压到 41，是不是靠「把两个人并成一条」换来的？
判据：每条轨迹里，检测框高度（640 像素）的最大/最小比、以及相邻帧框高突变 >30% 的次数。
真人身材在同一机位下高度变化有限；近/远两人被并成一条，框高会出现 2 倍以上的摆动。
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


def run(rows, Hg, footmap):
    def measure(p, Hg2):
        b = p['bbox']
        fx, fy = footmap[id(p)]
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


def stats(out):
    per = {}
    for t, cur in out:
        for tid, it in cur:
            per.setdefault(tid, []).append(it['h'])
    ratios, jumps = [], 0
    for tid, hs in per.items():
        if len(hs) < 10:
            continue
        ratios.append(max(hs) / max(1e-6, min(hs)))
        for a, b in zip(hs, hs[1:]):
            if abs(b - a) / max(1e-6, a) > 0.30:
                jumps += 1
    r = np.array(ratios)
    return len(per), float(np.median(r)), float(np.percentile(r, 90)), int((r > 2.0).sum()), jumps


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    link = FS.build_links(rows)
    nfr = len(rows)

    # 重建 raw 与 c3 的脚点表
    raw = {}
    c3 = {}
    for i, row in enumerate(rows):
        for j, p in enumerate(row[1] or []):
            raw[id(p)] = FS.foot_of(p['bbox'], p['kpts'])
            b2, kp2 = FS.smooth_person(rows, link, i, j, 3)
            c3[id(p)] = FS.foot_of(b2, kp2)

    print('%-6s %7s %10s %10s %12s %10s' %
          ('变体', 'ID 数', '框高比中位', 'p90', '框高比>2 条', '框高突变'))
    for nm, fm in (('raw', raw), ('c3', c3)):
        out, nid = run(rows, Hg, fm)
        n, md, p90, bad, jumps = stats(out)
        print('%-6s %7d %10.2f %10.2f %12d %10d' % (nm, nid, md, p90, bad, jumps))


if __name__ == '__main__':
    main()
