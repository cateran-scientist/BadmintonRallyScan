# -*- coding: utf-8 -*-
"""用完整 TrackNet 轨迹评估球落判定：对照 13 个人标球落，统计检出/误报。"""
import sys

import numpy as np

sys.path.insert(0, r'P:\tracknet')
import _vh_land_v3 as V

LABELS = [0.48, 12.16, 15.86, 43.67, 45.56, 67.34, 72.63, 77.78,
          106.13, 110.93, 141.08, 144.68, 173.40]


def main(csv, off=0.0, tol=0.5):
    cands, dead, tracks, xs, ys, vs = V.detect(csv, off)
    print('轨迹 %d 条，候选球落 %d 个（0-176s）' % (len(tracks), len(cands)))
    for c, d in zip(cands, dead):
        if 0 <= c[0] <= 176:
            print('  %7.2f  %-5s %-16s dead=%.1fs' % (c[0], c[1], c[2], d[1]))
    times = [c[0] for c in cands if 0 <= c[0] <= 176]
    used, hits = set(), []
    for L in LABELS:
        best, bi = 1e9, -1
        for k, t in enumerate(times):
            if k in used:
                continue
            if abs(t - L) < best:
                best, bi = abs(t - L), k
        if bi >= 0 and best <= tol:
            used.add(bi)
            hits.append((L, times[bi]))
        else:
            hits.append((L, None))
    print('\n±%.1fs 检出 %d/%d = %.0f%%' % (tol, sum(h is not None for _, h in hits), len(LABELS),
                                           100.0 * sum(h is not None for _, h in hits) / len(LABELS)))
    for L, h in hits:
        if h is None:
            near = min(times, key=lambda t: abs(t - L)) if times else float('nan')
            print('  ✗ %7.2f  最近 %7.2f' % (L, near))
        else:
            print('  ✓ %7.2f  -> %7.2f (%+.2fs)' % (L, h, h - L))
    extra = [times[k] for k in range(len(times)) if k not in used]
    print('误报候选 %d 个: %s' % (len(extra), ' '.join('%.2f' % t for t in extra)))


if __name__ == '__main__':
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
