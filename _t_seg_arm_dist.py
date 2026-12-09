# -*- coding: utf-8 -*-
"""前臂/上臂颜色的逐帧分布：吴到底是不是被上衣染粉了（2026-12-10 00:2x）

表 1 显示六人前臂的 b（黄）都在 +10~+14，唯独 a（红）差别大：
  吴 a=+12.9，其余 −5 ~ +7。若真是皮肤，a 不该差 8~18。
本脚本按帧看分布：如果只是「某些帧手臂横过身体」才变红，a 的分布会是双峰。
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, MA3, CN = z['meta'], z['na'], z['ma3'], z['cn']
NAMES = [str(x) for x in z['names']]
NS = len(NAMES)
frame = META[:, 0].astype(int); who = META[:, 3].astype(int)
LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
ARM_U = [j for j, nm in enumerate(NAMES) if nm.startswith('uarm')]
ARM_F = [j for j, nm in enumerate(NAMES) if nm.startswith('farm')]
TOR = [j for j, nm in enumerate(NAMES) if nm.startswith('torso')]

print('=' * 104)
print('前臂 (farm) 颜色的逐帧分布：p5 / p50 / p95 —— 双峰说明「有时被染色，有时没有」')
print('=' * 104)
print('%-8s %5s %18s %18s %18s %10s' % ('姓名', '帧数', 'a 红', 'b 黄', 'L 亮', 'a>10 占比'))
for w in sorted(set(who.tolist())):
    s = (who == w)
    v = MA3[s][:, ARM_F, :][NA[s][:, ARM_F] > 0]
    if len(v) < 10:
        continue
    q = lambda c: '%.1f / %.1f / %.1f' % tuple(np.percentile(v[:, c], [5, 50, 95]))
    print('%-8s %5d %18s %18s %18s %9.1f%%'
          % (HN[w], len(v), q(1), q(2), q(0), 100.0 * (v[:, 1] > 10).mean()))
print()

print('=' * 104)
print('上臂 (uarm) 同样：')
print('=' * 104)
print('%-8s %5s %18s %18s %18s' % ('姓名', '帧数', 'a 红', 'b 黄', 'L 亮'))
for w in sorted(set(who.tolist())):
    s = (who == w)
    v = MA3[s][:, ARM_U, :][NA[s][:, ARM_U] > 0]
    if len(v) < 10:
        continue
    q = lambda c: '%.1f / %.1f / %.1f' % tuple(np.percentile(v[:, c], [5, 50, 95]))
    print('%-8s %5d %18s %18s %18s' % (HN[w], len(v), q(1), q(2), q(0)))
print()

print('=' * 104)
print('吴：a 值最高 / 最低的帧（看看到底是哪一种姿势）')
print('=' * 104)
w = [i for i in set(who.tolist()) if HN[i] == '吴'][0]
s = (who == w)
idx = np.where(s)[0]
va = MA3[idx][:, ARM_F, 1]
na = NA[idx][:, ARM_F]
ok = na > 0
score = np.where(ok, va, np.nan)
per = np.nanmean(score, 1)
order = np.argsort(per)
print('a 最小 6 帧：')
for k in order[:6]:
    print('  帧 %5d  a=%.1f  b=%.1f  L=%.1f' % (frame[idx[k]], per[k],
                                               np.nanmean(np.where(ok[k], MA3[idx[k]][ARM_F, 2], np.nan)),
                                               np.nanmean(np.where(ok[k], MA3[idx[k]][ARM_F, 0], np.nan))))
print('a 最大 6 帧：')
for k in order[-6:][::-1]:
    print('  帧 %5d  a=%.1f  b=%.1f  L=%.1f' % (frame[idx[k]], per[k],
                                               np.nanmean(np.where(ok[k], MA3[idx[k]][ARM_F, 2], np.nan)),
                                               np.nanmean(np.where(ok[k], MA3[idx[k]][ARM_F, 0], np.nan))))
