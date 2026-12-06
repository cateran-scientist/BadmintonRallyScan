"""核对两件事：
1. 服务端 _foot_point（Python）与前端 footPtOf（JS 抽取）逐框给出同一个坐标；
2. 用新脚点重跑追踪，看 ID 数变化（§17.7.3 预告「抖动变大，要在追踪里平滑」）。
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np                      # noqa: E402
import app_server as A                   # noqa: E402
import rally_stream as rs                # noqa: E402
import _t_gap_story as S                 # noqa: E402

d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
rows = d['people']['ylp640']

# ---- 1. JS 与 Python 的脚点一致性 ----
js = json.load(open(ROOT / '_t_js_foot.json', encoding='utf-8'))
n = bad = 0
maxd = 0.0
for i, j, jx, jy in js:
    p = rows[i][1][j]
    b = p['bbox']
    kp = [[q[0] * 640, q[1] * 360, q[2]] for q in p['kpts']]   # 归一化 → 640×360 像素
    px, py = A._foot_point([b[0] * 640, b[1] * 360, b[2] * 640, b[3] * 360], kp)
    py /= 1.0
    dd = max(abs(px / 640 - jx), abs(py / 360 - jy))
    maxd = max(maxd, dd)
    n += 1
    if dd > 1e-4:
        bad += 1
print('脚点比对：%d 个框，不一致 %d 个，最大差 %.2e（归一化坐标）' % (n, bad, maxd))

# ---- 2. 三档脚点的统计（旧 / 新） ----
def old_foot(p):
    b, kp = p['bbox'], p['kpts']
    xs = [kp[i][0] for i in (5, 6, 11, 12) if kp[i][2] >= 0.2]
    return (sum(xs) / len(xs)) if len(xs) >= 2 else (b[0] + b[2]) / 2, b[3]


def new_foot(p):
    b = p['bbox']
    kp = [[q[0] * 640, q[1] * 360, q[2]] for q in p['kpts']]
    px, py = A._foot_point([b[0] * 640, b[1] * 360, b[2] * 640, b[3] * 360], kp)
    return px / 640, py / 360


cnt = {'2': 0, '1': 0, '0': 0}
special = 0
for r in rows:
    for p in (r[1] or []):
        kp = [[q[0] * 640, q[1] * 360, q[2]] for q in p['kpts']]
        ys = []
        for ai, ki in ((15, 14), (16, 13)):
            a, k = kp[ai], kp[ki]
            if a[2] < 0.2 or k[2] < 0.2 or not (a[1] > k[1]):
                continue
            ys.append(a[1] + A.FOOT_K * (a[1] - k[1]))
        cnt[str(len(ys))] += 1
print('分支分布：两只脚底 %s / 一只 %s / 都没有(退框底) %s'
      % (cnt['2'], cnt['1'], cnt['0']))

# ---- 3. 新旧脚点差异（米制）+ 帧间抖动 ----
st = json.load(open(ROOT / 'app_state.json', encoding='utf-8'))
court = next(v.get('court') for k, v in st.items()
             if isinstance(v, dict) and 'annot.mp4' in str(k))
Hg = rs._ground_homography(court, 640, 360)
SC = (rs.COURT_W_M / rs.GR_W, rs.COURT_L_M / rs.GR_H)


def g(x, y):
    v = Hg @ np.array([x * 640, y * 360, 1.0])
    return (v[0] / v[2] * SC[0], v[1] / v[2] * SC[1])


diffs = []
for r in rows:
    for p in (r[1] or []):
        a = g(*old_foot(p))
        bq = g(*new_foot(p))
        diffs.append(np.hypot(bq[0] - a[0], bq[1] - a[1]))
diffs = np.array(diffs)
print('新旧脚点地面差：中位 %.3f / p95 %.3f / p99 %.3f / 最大 %.2f m（%d 个框）'
      % (np.median(diffs), np.percentile(diffs, 95), np.percentile(diffs, 99),
         diffs.max(), len(diffs)))
