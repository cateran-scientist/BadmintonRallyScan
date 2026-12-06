"""临时核查 2：t=1.667 那一帧，被遮小人(#3) 与近处大人(#1) / 远区另一人(#2) 的框重叠度。
目的：验证「遮挡判据改成框 IoU>=0.2 或包含度>=0.2」在这一例到底成不成立。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402

W, H = 640, 360
SC = (rs.COURT_W_M / rs.GR_W, rs.COURT_L_M / rs.GR_H)


def load_court():
    with open(ROOT / 'app_state.json', encoding='utf-8') as f:
        st = json.load(f)
    for k, v in st.items():
        if isinstance(v, dict) and 'annot.mp4' in str(k):
            return v.get('court')
    return None


def pxbox(b):
    return b[0] * W, b[1] * H, b[2] * W, b[3] * H


def iou_inter(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / max(1e-9, aa + bb - inter), inter / max(1e-9, aa), inter / max(1e-9, bb)


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(load_court(), W, H)

    def proj(x, y):
        v = Hg @ np.array([x, y, 1.0])
        return (v[0] / v[2] * SC[0], v[1] / v[2] * SC[1])

    var = sys.argv[1] if len(sys.argv) > 1 else 'ylp640'
    rows = d['people'][var]
    for target in (1.633, 1.667):
        row = min(rows, key=lambda r: abs(r[0] - target))
        print('\n=== %s  t=%.3f ===' % (var, row[0]))
        items = []
        for j, p in enumerate(row[1] or []):
            b = pxbox(p['bbox'])
            kp = p['kpts']
            xs = [kp[i][0] * W for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
            tx = (sum(xs) / len(xs)) if len(xs) >= 2 else (b[0] + b[2]) / 2
            f = proj(tx, b[3])
            items.append(dict(j=j, sc=p.get('score', float('nan')), b=b, f=f,
                              h=b[3] - b[1], w=b[2] - b[0], tx=tx, ty=b[3]))
            print('  adj#%d  score %.2f  框[%6.1f %6.1f %6.1f %6.1f] %.0fx%.0f  地面(%.2f, %.2f)'
                  % (j, items[-1]['sc'], b[0], b[1], b[2], b[3],
                     items[-1]['w'], items[-1]['h'], f[0], f[1]))
        print('  两两关系：')
        for a in range(len(items)):
            for c in range(a + 1, len(items)):
                iou, ca, cb = iou_inter(items[a]['b'], items[c]['b'])
                dm = math.hypot(items[a]['f'][0] - items[c]['f'][1] * 0
                                - items[c]['f'][0], items[a]['f'][1] - items[c]['f'][1])
                print('    #%d <-> #%d   IoU %.3f  包含度 %.2f / %.2f   地面距 %.2f m'
                      % (items[a]['j'], items[c]['j'], iou, ca, cb, dm))


if __name__ == '__main__':
    main()
