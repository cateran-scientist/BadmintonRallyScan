# 只读：查清「骨架链解髋高」剩下的唯一疑点 —— 球面求交给出两个解，选哪个？
#
# _t_leg_ident.py 已发现：髋高对腿长假设几乎不敏感（整张网格跨度只 5~7 cm）。
# 原因几何上很清楚：相机高 1.69 m、髋高约 0.83 m，视线近乎水平，
# 沿视线移动 10 cm 只让高度变约 1 cm（却让纵深变 10 cm）。
# 所以真正要验的是：① 每帧候选有几个、z 相差多少；② 物理约束能不能唯一确定分支；
# ③ 选错分支时，重心垂心的地面位置会差多少。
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

# 取一个解剖上合理的腿长（踝→膝 0.43，膝→髋 0.43，合计 0.86 m）
LS = LT = 0.43
ZH_LO, ZH_HI = 0.45, 1.15          # 成人髋高的物理范围（屈膝准备姿到站直）


def cands(d):
    """按 _t_com_fit.chain_candidates 的同一算法，但把膝点高度也带出来。"""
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
                out.append({'leg': leg, 'Zh': float(H[2]), 'Kz': float(K[2]),
                            'H': H, 'K': K})
    return out


def phys_ok(c):
    """物理约束：膝在踝与髋之间；髋高在成人范围内。"""
    return (ZA - 0.02 <= c['Kz'] <= c['Zh'] + 0.02) and (ZH_LO <= c['Zh'] <= ZH_HI)


print('相机 C = (%.2f, %.2f, %.2f) m；腿长 Ls=Lt=%.2f m；踝高 z_a=%.2f m'
      % (C[0], C[1], C[2], LS, ZA))
print('髋高物理范围 %.2f ~ %.2f m' % (ZH_LO, ZH_HI))

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n=== %s：#%d，%s ~ %s，%d 帧 ==='
          % (name, tid, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))
    n_any = n_phys = n_unique = 0
    spreads, chosen, alt_gap = [], [], []
    for d in S:
        cs = cands(d)
        if not cs:
            continue
        n_any += 1
        ok = [c for c in cs if phys_ok(c)]
        if not ok:
            continue
        n_phys += 1
        zs = sorted(c['Zh'] for c in ok)
        spreads.append(zs[-1] - zs[0])
        if len(ok) == 1:
            n_unique += 1
        # 「选定」= 物理可行里 z 居中的那个；「备选」= 离它最远的那个
        mid = ok[len(ok) // 2]
        far = max(ok, key=lambda c: abs(c['Zh'] - mid['Zh']))
        chosen.append(mid)
        if far is not mid:
            g0 = at_z(d['hipM'][0], d['hipM'][1], mid['Zh'])
            g1 = at_z(d['hipM'][0], d['hipM'][1], far['Zh'])
            alt_gap.append((abs(far['Zh'] - mid['Zh']),
                            float(np.hypot(*(g0[:2] - g1[:2])))))
    print('  有候选的帧 %d/%d；物理约束后仍有解 %d 帧；其中只剩 1 个解 %d 帧'
          % (n_any, len(S), n_phys, n_unique))
    if spreads:
        print('  同一帧内候选髋高的跨度：中位 %.3f m，p90 %.3f m，最大 %.3f m'
              % (np.median(spreads), np.percentile(spreads, 90), max(spreads)))
    if alt_gap:
        dz = [a for a, _ in alt_gap]
        dg = [b for _, b in alt_gap]
        print('  若改选「另一个分支」：髋高差中位 %.3f m → 重心垂心地面位置差中位 %.3f m，p90 %.3f m'
              % (np.median(dz), np.median(dg), np.percentile(dg, 90)))
    if chosen:
        zz = [c['Zh'] for c in chosen]
        kz = [c['Kz'] for c in chosen]
        print('  选定分支：髋高 中位 %.3f（p10 %.3f / p90 %.3f）m；膝高 中位 %.3f m；'
              '髋高帧间变化中位 %.4f m'
              % (np.median(zz), np.percentile(zz, 10), np.percentile(zz, 90),
                 np.median(kz),
                 np.median([abs(b - a) for a, b in zip(zz, zz[1:])])))
        # 分支在时间上是否稳定：膝高相对髋高的次序有没有翻转
        flip = sum(1 for a, b in zip(chosen, chosen[1:])
                   if (a['Kz'] - a['Zh']) * (b['Kz'] - b['Zh']) < 0)
        print('  相邻帧「膝在髋上/下」翻转次数：%d / %d' % (flip, len(chosen) - 1))
        # 重心垂心轨迹
        Gs = np.array([at_z(d['hipM'][0], d['hipM'][1], c['Zh'])
                       for d, c in zip(S, chosen) if c])
        if len(Gs) > 2:
            print('  重心垂心：X %.2f~%.2f，Y %.2f~%.2f；首尾位移 %.2f m'
                  % (Gs[:, 0].min(), Gs[:, 0].max(), Gs[:, 1].min(), Gs[:, 1].max(),
                     float(np.hypot(*(Gs[-1][:2] - Gs[0][:2])))))
