# 只读：分支歧义能不能用「腿骨倾角」判开？
#
# _t_leg_branch.py 已量出：每帧物理可行的解有 2 个以上，髋高差约 0.10 m，
# 选错分支会让重心垂心地面位置差 0.6~1.1 m。而「膝在踝与髋之间」这类约束判不开。
# 这里试一个更硬的约束：真人的小腿（踝→膝）和大腿（膝→髋）大致是竖直的，
# 选错分支时腿会「躺平」。看两个分支的倾角分布是否分得开。
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_com_fit.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('SEGS = ('))
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C, ZA = G['C'], G['ZA']
seg, at_z, ray = G['seg'], G['at_z'], G['ray']
fmt = G['fmt']

SEGS = (('A 走 6 步', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))
LS = LT = 0.43
ZH_LO, ZH_HI = 0.45, 1.15


def cands(d):
    out = []
    for leg, an, kn, hp in (('L', d['anL'], d['knL'], d['hipL']),
                            ('R', d['anR'], d['knR'], d['hipR'])):
        if not (an and kn and hp):
            continue
        A = at_z(an[0], an[1], ZA)
        for sk in G['sphere_s'](kn[0], kn[1], A, LS):
            if sk <= 0:
                continue
            K = C + sk * ray(kn[0], kn[1])
            for sh in G['sphere_s'](hp[0], hp[1], K, LT):
                if sh <= 0:
                    continue
                H = C + sh * ray(hp[0], hp[1])
                if not (ZH_LO <= H[2] <= ZH_HI and ZA - 0.02 <= K[2] <= H[2] + 0.02):
                    continue
                v1, v2 = K - A, H - K
                a1 = math.degrees(math.acos(max(-1, min(1, v1[2] / LS))))
                a2 = math.degrees(math.acos(max(-1, min(1, v2[2] / LT))))
                out.append({'leg': leg, 'Zh': float(H[2]), 'Kz': float(K[2]),
                            'a_shank': a1, 'a_thigh': a2, 'H': H, 'K': K,
                            'depth': float(H[1])})
    return out


def q(v, p):
    return float(np.percentile(v, p)) if len(v) else float('nan')


print('相机 C = (%.2f, %.2f, %.2f) m；腿长 Ls=Lt=%.2f m' % (C[0], C[1], C[2], LS))

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n=== %s：#%d，%d 帧 ===' % (name, tid, len(S)))
    allc = []
    for d in S:
        cs = cands(d)
        if cs:
            allc.append((d, cs))
    if not allc:
        print('  无解')
        continue
    # 按纵深把所有候选分成「近 / 远」两簇，看倾角
    dep = [c['depth'] for _, cs in allc for c in cs]
    mid = q(dep, 50)
    near = [c for _, cs in allc for c in cs if c['depth'] <= mid]
    far = [c for _, cs in allc for c in cs if c['depth'] > mid]
    for tag, grp in (('近簇', near), ('远簇', far)):
        if not grp:
            continue
        print('  %s（%d 个）：髋高 中位 %.3f m；小腿倾角 中位 %.1f°（p10 %.1f / p90 %.1f）；'
              '大腿倾角 中位 %.1f°（p10 %.1f / p90 %.1f）'
              % (tag, len(grp), q([c['Zh'] for c in grp], 50),
                 q([c['a_shank'] for c in grp], 50), q([c['a_shank'] for c in grp], 10),
                 q([c['a_shank'] for c in grp], 90),
                 q([c['a_thigh'] for c in grp], 50), q([c['a_thigh'] for c in grp], 10),
                 q([c['a_thigh'] for c in grp], 90)))

    # 逐帧：倾角约束能不能把解唯一化
    for lim in (35, 45, 60, 75):
        n_uniq = n_any = 0
        for _, cs in allc:
            keep = [c for c in cs if c['a_shank'] <= lim and c['a_thigh'] <= lim]
            if keep:
                n_any += 1
            if len(keep) == 1:
                n_uniq += 1
        print('  倾角 ≤ %d°：有解 %d/%d 帧，其中唯一解 %d 帧'
              % (lim, n_any, len(allc), n_uniq))

    # 若倾角 ≤ 45° 能定出唯一解，看它的轨迹
    picks = []
    for d, cs in allc:
        keep = [c for c in cs if c['a_shank'] <= 45 and c['a_thigh'] <= 45]
        if len(keep) == 1:
            picks.append((d, keep[0]))
    if len(picks) >= 5:
        zz = [c['Zh'] for _, c in picks]
        Gs = np.array([at_z(d['hipM'][0], d['hipM'][1], c['Zh']) for d, c in picks])
        print('  倾角 ≤45° 的唯一解（%d 帧）：髋高 中位 %.3f（p10 %.3f / p90 %.3f）m，'
              '帧间变化中位 %.4f m；重心垂心首尾位移 %.2f m'
              % (len(picks), q(zz, 50), q(zz, 10), q(zz, 90),
                 float(np.median([abs(b - a) for a, b in zip(zz, zz[1:])])),
                 float(np.hypot(*(Gs[-1][:2] - Gs[0][:2])))))
    else:
        print('  倾角 ≤45° 的唯一解只有 %d 帧（不够用）' % len(picks))
