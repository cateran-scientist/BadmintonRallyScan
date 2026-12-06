"""临时核查（只读 pose_exp_results.json，不碰 app_state / 不写生产文件）。

用户质疑：1.7 s 消失、2.33 s 回归，同一人脚点差不应超过 0.5 m，
而任务书 §17.3 写了「两人地面位置相距 5.9 m」。
这里逐帧打印 t=1.3~2.7 s 的每个人：框、分数、米制脚点，看 5.9 m 到底是哪两点的距离。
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
FPS = 30
SC = (rs.COURT_W_M / rs.GR_W, rs.COURT_L_M / rs.GR_H)


def load_court():
    with open(ROOT / 'app_state.json', encoding='utf-8') as f:
        st = json.load(f)
    for k, v in st.items():
        if isinstance(v, dict) and 'annot.mp4' in str(k):
            return v.get('court')
    return None


def proj(Hg, x, y):
    v = Hg @ np.array([x, y, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (v[0] / v[2] * SC[0], v[1] / v[2] * SC[1])


def torso_x(b, kp):
    xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
    if len(xs) >= 2:
        return sum(xs) / len(xs)
    return (b[0] + b[2]) / 2.0


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    court = load_court()
    Hg = rs._ground_homography(court, W, H)
    var = sys.argv[1] if len(sys.argv) > 1 else 'ylp640'
    rows = d['people'][var]
    t0, t1 = 1.30, 2.70
    print('variant=%s  frames %d' % (var, len(rows)))
    print('%7s %-4s %6s %5s %5s %5s   %7s %7s   %s'
          % ('t', 'idx', 'score', 'x', 'y', 'w', 'bx', 'by', 'h'))
    snap = {}
    for i, row in enumerate(rows):
        t = row[0]
        if not (t0 <= t <= t1):
            continue
        boxes = row[1] or []
        for j, p in enumerate(boxes):
            b, kp = p['bbox'], p['kpts']
            sc = p.get('score', p.get('conf', float('nan')))
            ix = torso_x(b, kp) * W
            iy = b[3] * H
            f = proj(Hg, ix, iy)
            print('%7.3f %-4d %6.2f %5.1f %5.1f %5.1f   %7.2f %7.2f   %.0f'
                  % (t, j, sc, ix, iy, (b[2] - b[0]) * W,
                     f[0] if f else float('nan'), f[1] if f else float('nan'),
                     (b[3] - b[1]) * H))
            snap.setdefault(round(t, 3), []).append((j, sc, f, b))
        print('  --- 帧 %d 共 %d 人  t=%.3f' % (i, len(boxes), t))

    print('\n=== 关键帧两两距离（米） ===')
    for tt in (1.667, 1.700, 2.300, 2.333, 2.367):
        cand = [k for k in snap if abs(k - tt) <= 0.017]
        if not cand:
            continue
        k = min(cand, key=lambda z: abs(z - tt))
        lst = snap[k]
        print('t=%.3f  %d 人' % (k, len(lst)))
        for a in range(len(lst)):
            for b2 in range(a + 1, len(lst)):
                fa, fb = lst[a][2], lst[b2][2]
                if fa and fb:
                    print('   #%d(%.2f) <-> #%d(%.2f): %.2f m  (y %.2f vs %.2f)'
                          % (lst[a][0], lst[a][1], lst[b2][0], lst[b2][1],
                             math.hypot(fa[0] - fb[0], fa[1] - fb[1]), fa[1], fb[1]))


if __name__ == '__main__':
    main()
