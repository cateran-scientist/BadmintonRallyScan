# 只读：核对「髋高」定义，并量化骨架链的一个隐患
# 隐患：cands() 对**两条腿都**用 `A = at_z(an, ZA=0.08)` 当锚点 —— 即假设两只踝都在离地 8 cm。
#       但走步/蹬跨步时总有一只脚在空中，那条腿的候选是**错的**。
# 这里量：左右两条腿各自解出的髋高差多少？差别大的帧占比多少？
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_constraint.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('# ====')
           and '§2' in src[i + 1])
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C, ZA, LS, LT = G['C'], G['ZA'], G['LS'], G['LT']
at_z, seg, fmt, cands = G['at_z'], G['seg'], G['fmt'], G['cands']
VID_W, VID_H = G['VID_W'], G['VID_H']

print('定义核对')
print('  ZA = %.2f m  —— 踝关节离地高度（脚平踩地面时）' % ZA)
print('  Zh = H[2]    —— 髋关节的 z 坐标，**地面平面 z=0**')
print('  ⇒ 「髋高」= 髋关节到**地面**的竖直距离，不是髋到脚底。')
print('  腿长 Ls+Lt = %.2f m 是髋到踝的直线距离（腿伸直时）' % (LS + LT))
print('  髋高物理上限 = Ls+Lt+ZA = %.2f m（脚平踩、腿完全伸直）' % (LS + LT + ZA))
print('  脚平踩时脚底就在 z=0，所以「髋到脚底」= 髋高；脚跟抬起时两者不等。')

SEGS = (('A 走 6 步', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n=== %s：#%d，%d 帧 ===' % (name, tid, len(S)))
    dz, nboth = [], 0
    for d in S:
        cs = cands(d)
        if not cs['L'] or not cs['R']:
            continue
        nboth += 1
        # 两条腿各自「最接近」的髋高（取中位候选）
        zl = np.median([c['Zh'] for c in cs['L']])
        zr = np.median([c['Zh'] for c in cs['R']])
        dz.append(zl - zr)
    dz = np.array(dz)
    print('  两条腿都有候选的帧：%d / %d' % (nboth, len(S)))
    if len(dz) == 0:
        continue
    print('  左腿髋高 − 右腿髋高：中位 %+.3f m，|差| 中位 %.3f m，p90 %.3f m，最大 %.3f m'
          % (np.median(dz), np.median(np.abs(dz)), np.percentile(np.abs(dz), 90),
             np.abs(dz).max()))
    for thr in (0.03, 0.06, 0.10):
        n = int((np.abs(dz) > thr).sum())
        print('    |差| > %.2f m：%3d 帧（%.1f%%）' % (thr, n, 100.0 * n / len(dz)))
    # 差值的符号随时间翻转吗？（翻转 = 支撑脚换人）
    flip = int((np.sign(dz[1:]) * np.sign(dz[:-1]) < 0).sum())
    print('    相邻帧符号翻转 %d 次（换支撑脚的次数下界）' % flip)
