"""「脚底高于膝盖」核查（2026-12-06）。

用户问：170 s 数据里，抬腿/踢腿导致「脚底高于膝盖」的帧出现过吗？
答案：0 次（3 个变体、约 3.7 万条小腿全查）。

判据（图像坐标 y 向下为正）：
  踝 y <= 膝 y                    → 踝在膝上方（抬腿/踢腿）
  踝 y + 0.46*(踝-膝) y <= 膝 y   → 脚底（沿小腿外延 0.46 倍）在膝上方
另统计小腿偏离竖直的角度，判断「小腿有多横」。

配套截图脚本：_t_knee_shot2.py → .screenshots/knee_check.png
"""
import json, math, sys

import numpy as np

sys.path.insert(0, '.')

K = 0.46
CONF = 0.2
H, W = 360.0, 640.0

d = json.load(open('pose_exp_results.json', encoding='utf-8'))

for v in d['variants']:
    rows = d['people'][v]
    recs = []           # (垂直度 dy/len, t, 侧, dx, dy, 长, 框高, 分数)
    no_conf = 0
    ankle_above = 0
    sole_above = 0
    n = 0
    for row in rows:
        t = row[0]
        for p in (row[1] or []):
            b, kp = p['bbox'], p['kpts']
            if len(kp) < 17:
                no_conf += 1
                continue
            n += 1
            for an, kn, sd in ((15, 13, 'L'), (16, 14, 'R')):
                if kp[an][2] < CONF or kp[kn][2] < CONF:
                    no_conf += 1
                    continue
                dy = (kp[an][1] - kp[kn][1]) * H
                dx = (kp[an][0] - kp[kn][0]) * W
                ln = math.hypot(dx, dy)
                if dy <= 0:
                    ankle_above += 1
                if dy + K * dy <= 0:
                    sole_above += 1
                if ln < 1:
                    continue
                recs.append((dy / ln, t, sd, dx, dy, ln, (b[3] - b[1]) * H, p['score']))
    a = np.array([r[0] for r in recs])
    print('%s：人帧 %d，可判小腿 %d 条' % (v, n, len(recs)))
    print('  脚底高于膝盖 %d 次 ；踝高于膝 %d 次 ；关键点置信度不足（判不了）%d 处'
          % (sole_above, ankle_above, no_conf))
    print('  踝 y − 膝 y (px)：最小 %+.1f  中位 %+.1f  最大 %+.1f'
          % (min(r[4] for r in recs), np.median([r[4] for r in recs]),
             max(r[4] for r in recs)))
    print('  小腿垂直度 dy/len：最小 %.2f  p1 %.2f  p5 %.2f  中位 %.2f'
          % (a.min(), np.percentile(a, 1), np.percentile(a, 5), np.median(a)))
    print('  偏离竖直 >46° 的 %d 条 (%.2f%%)，>60° 的 %d 条 (%.2f%%)'
          % ((a < 0.7).sum(), 100 * (a < 0.7).mean(), (a < 0.5).sum(), 100 * (a < 0.5).mean()))
    recs.sort(key=lambda r: r[0])
    print('  最偏的 5 条：')
    for r in recs[:5]:
        print('     %d:%05.2f %s 偏 %.0f°  Δy=%+.1f dx=%+.1f 小腿 %.1f px  框高 %.0f 分 %.2f'
              % (int(r[1] // 60), r[1] % 60, r[2], math.degrees(math.acos(min(1, abs(r[0])))),
                 r[4], r[3], r[5], r[6], r[7]))
    print()
