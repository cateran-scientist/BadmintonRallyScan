"""临时核查 3：把断轨上限抬到 20 / 25 帧，1.667~2.333 s 这一例到底能不能接回同一条。

复刻 _t_pose_gapstats.run_tracker 的判据，只加「每帧每个检测分到的轨迹 ID」的轨迹记录。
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
MAX_STEP = 0.40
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
    return (sum(xs) / len(xs)) if len(xs) >= 2 else (b[0] + b[2]) / 2.0


def measure(p, Hg):
    b, kp = p['bbox'], p['kpts']
    f = proj(Hg, torso_x(b, kp) * W, b[3] * H)
    if f is None or not all(map(math.isfinite, f)):
        return None
    if f[0] < -12 or f[0] > 18 or f[1] < -12 or f[1] > 26:
        return None
    return dict(f=f, w=(b[2] - b[0]) * W, h=(b[3] - b[1]) * H)


def run(rows, Hg, gap_plain, gap_occ, t0, t1):
    active, next_id = [], 1
    out = []
    for i, row in enumerate(rows):
        t, boxes = row[0], (row[1] or [])
        infos = [m for m in (measure(p, Hg) for p in boxes) if m]
        for tr in active:
            tr['pred'] = tr['z']
        live = [tr for tr in active if i - tr['last'] <= max(gap_plain, gap_occ)]
        used = [False] * len(infos)
        cand = []
        for tr in live:
            gl = gap_plain
            for o in live:
                if o is tr:
                    continue
                if math.hypot(tr['pred'][0] - o['pred'][0],
                              tr['pred'][1] - o['pred'][1]) < 1.0:
                    gl = gap_occ
                    break
            if i - tr['last'] > gl:
                continue
            for j, it in enumerate(infos):
                gap = i - tr['last']
                step = math.hypot(it['f'][0] - tr['z'][0], it['f'][1] - tr['z'][1])
                size_ok = (0.5 <= (it['w'] + 1) / (tr['w'] + 1) <= 2.0 and
                           0.5 <= (it['h'] + 1) / (tr['h'] + 1) <= 2.0)
                if step > MAX_STEP * min(gap, 8) + 0.05 or not size_ok:
                    continue
                cand.append((step, tr, j, gap))
        cand.sort(key=lambda z: z[0])
        for _s, tr, j, _g in cand:
            if used[j] or tr.get('taken'):
                continue
            used[j] = True
            tr['taken'] = True
            tr['z'] = infos[j]['f']
            tr['w'], tr['h'] = infos[j]['w'], infos[j]['h']
            tr['last'] = i
            if t0 <= t <= t1:
                out.append((t, j, tr['id']))
        for tr in live:
            tr.pop('taken', None)
        for j, it in enumerate(infos):
            if used[j]:
                continue
            tr = dict(id=next_id, z=it['f'], pred=it['f'], w=it['w'], h=it['h'], last=i)
            next_id += 1
            active.append(tr)
            if t0 <= t <= t1:
                out.append((t, j, tr['id']))
        active = [tr for tr in active if i - tr['last'] <= max(gap_plain, gap_occ)]
    return out, next_id - 1


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(load_court(), W, H)
    for var in ('ylp640', 'ylp320', 'ylp256'):
        if var not in d['people']:
            continue
        rows = d['people'][var]
        print('\n===== %s =====' % var)
        for gp, go in ((8, 30), (20, 90), (25, 90), (90, 90)):
            out, nid = run(rows, Hg, gp, go, 1.55, 2.45)
            ids = {}
            for t, j, i in out:
                ids.setdefault(round(t, 3), []).append(i)
            print('  上限 %d/%d：总 ID %d' % (gp, go, nid))
            for t in sorted(ids):
                if 1.60 <= t <= 2.40:
                    print('      t=%.3f  IDs %s' % (t, sorted(ids[t])))


if __name__ == '__main__':
    main()
