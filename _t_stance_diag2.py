# 只读：把 _t_stance_chain.py 的三件事做扎实
#   ① 用「支撑脚地面读数恒定」重判左右（首尾图像位移那个指标已证无效）
#   ② 只用支撑腿后，分支歧义还剩多少；换分支的代价
#   ③ 用踩地踝作绝对锚点，看「垂心相对支撑踝的偏移」能不能定分支
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_com_fit.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('SEGS = ('))
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C, ZA = G['C'], G['ZA']
seg, at_z, ray, sphere_s, fmt = G['seg'], G['at_z'], G['ray'], G['sphere_s'], G['fmt']
VID_W, VID_H = G['VID_W'], G['VID_H']

TID, T0, T1 = 1, 15.04, 19.30
EV = [(15.13, 'R', 'up'), (15.53, 'R', 'down'), (15.70, 'L', 'up'), (16.10, 'L', 'down'),
      (16.30, 'R', 'up'), (16.70, 'R', 'down'), (16.90, 'L', 'up'), (17.23, 'L', 'down'),
      (17.43, 'R', 'up'), (17.83, 'R', 'down'), (18.03, 'L', 'up'), (18.40, 'L', 'down'),
      (18.70, 'R', 'up'), (19.17, 'R', 'down')]


def support_state(t):
    st = {'L': True, 'R': True}
    for te, foot, ev in EV:
        if t >= te:
            st[foot] = (ev == 'down')
    return st


def support_runs():
    runs = []
    for foot in ('L', 'R'):
        ups = [te for te, f, ev in EV if f == foot and ev == 'up']
        dns = [te for te, f, ev in EV if f == foot and ev == 'down']
        if ups:
            runs.append((foot, T0, ups[0]))
        for k, tu in enumerate(ups):
            td = dns[k] if k < len(dns) else T1
            runs.append((foot, td, ups[k + 1] if k + 1 < len(ups) else T1))
    runs.sort(key=lambda r: r[1])
    return runs


def swing_runs():
    out = []
    for foot in ('L', 'R'):
        ups = [te for te, f, ev in EV if f == foot and ev == 'up']
        dns = [te for te, f, ev in EV if f == foot and ev == 'down']
        for k, tu in enumerate(ups):
            if k < len(dns):
                out.append((foot, tu, dns[k]))
    out.sort(key=lambda r: r[1])
    return out


S = seg(TID, T0, T1)
RUNS, SWINGS = support_runs(), swing_runs()
print('A 段 #%d：%s ~ %s，%d 帧' % (TID, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))


def ground_xyz(key, d):
    return at_z(d[key][0], d[key][1], ZA)


# ------------------------------------------------------------------
# §1 用「地面读数离散度」重判左右
#     支撑脚钉住 ⇒ at_z(踝, 0.08) 在支撑段内应恒定；摆动脚会大幅变化
# ------------------------------------------------------------------
print('\n=== §1 重判左右：支撑段内踝的地面读数离散度（越小越像踩地）===')
for key, tag in (('anL', 'kpt15（左髋11 侧）'), ('anR', 'kpt16（右髋12 侧）')):
    sup, swg = [], []
    for foot, a0, a1 in RUNS:
        a = [d for d in S if a0 <= d['t'] <= a1 and d[key]]
        if len(a) < 4:
            continue
        p = np.array([ground_xyz(key, d) for d in a])
        sup.append(float(np.hypot(p[:, 0].std(), p[:, 1].std())))
    for foot, a0, a1 in SWINGS:
        a = [d for d in S if a0 <= d['t'] <= a1 and d[key]]
        if len(a) < 4:
            continue
        p = np.array([ground_xyz(key, d) for d in a])
        swg.append(float(np.hypot(p[:, 0].std(), p[:, 1].std())))
    print('  %-20s 标注支撑段离散度 中位 %.3f m（%d 段）；标注摆动段 中位 %.3f m（%d 段）'
          % (tag, np.median(sup) if sup else float('nan'), len(sup),
             np.median(swg) if swg else float('nan'), len(swg)))

# 交叉检验：把标注的左右对调，看哪个自洽
print('  —— 对调左右再算一遍（若原标注正确，对调后支撑段离散度应明显变大）——')
for swap in (False, True):
    tot = []
    for foot, a0, a1 in RUNS:
        key = ('anR' if foot == 'L' else 'anL') if swap else ('anL' if foot == 'L' else 'anR')
        a = [d for d in S if a0 <= d['t'] <= a1 and d[key]]
        if len(a) < 4:
            continue
        p = np.array([ground_xyz(key, d) for d in a])
        tot.append(float(np.hypot(p[:, 0].std(), p[:, 1].std())))
    print('    %s：标注支撑段离散度 中位 %.3f m（%d 段）'
          % ('对调后' if swap else '原标注', np.median(tot) if tot else float('nan'), len(tot)))

# ------------------------------------------------------------------
# §2 只用支撑腿：分支歧义还剩多少
# ------------------------------------------------------------------
LS = LT = 0.43
ZH_LO, ZH_HI = 0.45, 1.15


def chain(d, foot):
    an, kn, hp = (d['anL'], d['knL'], d['hipL']) if foot == 'L' else (d['anR'], d['knR'], d['hipR'])
    if not (an and kn and hp):
        return []
    A = at_z(an[0], an[1], ZA)
    out = []
    for sk in sphere_s(kn[0], kn[1], A, LS):
        if sk <= 0:
            continue
        K = C + sk * ray(kn[0], kn[1])
        for sh in sphere_s(hp[0], hp[1], K, LT):
            if sh <= 0:
                continue
            H = C + sh * ray(hp[0], hp[1])
            out.append({'Zh': float(H[2]), 'Kz': float(K[2]), 'leg': foot})
    return out


def phys_ok(c):
    return (ZA - 0.02 <= c['Kz'] <= c['Zh'] + 0.02) and (ZH_LO <= c['Zh'] <= ZH_HI)


print('\n=== §2 只用支撑腿后的分支歧义 ===')
per = []
for d in S:
    st = support_state(d['t'])
    cs = []
    for f in ('L', 'R'):
        if st[f]:
            cs += [c for c in chain(d, f) if phys_ok(c)]
    per.append(cs)

# 单支撑帧：只可能来自一条腿 → 候选数与跨度
n1 = [len(c) for c, d in zip(per, S) if sum(support_state(d['t']).values()) == 1]
print('  单支撑帧 %d：有解的帧里候选数分布 %s'
      % (len(n1), {k: n1.count(k) for k in sorted(set(n1))}))
sp1, gg1 = [], []
for c, d in zip(per, S):
    if sum(support_state(d['t']).values()) != 1 or len(c) < 2:
        continue
    zs = sorted(x['Zh'] for x in c)
    sp1.append(zs[-1] - zs[0])
    g0 = at_z(d['hipM'][0], d['hipM'][1], zs[0])
    g1 = at_z(d['hipM'][0], d['hipM'][1], zs[-1])
    gg1.append(float(np.hypot(*(g0[:2] - g1[:2]))))
if sp1:
    print('  单支撑帧两分支：髋高差 中位 %.3f m（p90 %.3f）；垂心地面位置差 中位 %.3f m（p90 %.3f）'
          % (np.median(sp1), np.percentile(sp1, 90),
             np.median(gg1), np.percentile(gg1, 90)))

# 双支撑帧：两腿各两解 → 四种组合，两腿一致性能否唯一化
print('  双支撑帧：四组合（左×右）里两腿髋高差')
comb = {}
for c, d in zip(per, S):
    if sum(support_state(d['t']).values()) != 2:
        continue
    zl = sorted(x['Zh'] for x in c if x['leg'] == 'L')
    zr = sorted(x['Zh'] for x in c if x['leg'] == 'R')
    if len(zl) < 2 or len(zr) < 2:
        continue
    for a, b, nm in ((zl[0], zr[0], '低-低'), (zl[0], zr[1], '低-高'),
                     (zl[1], zr[0], '高-低'), (zl[1], zr[1], '高-高')):
        comb.setdefault(nm, []).append(abs(a - b))
for nm in ('低-低', '低-高', '高-低', '高-高'):
    v = comb.get(nm, [])
    if v:
        print('    %s：两腿髋高差 中位 %.3f m，p90 %.3f m（%d 帧）'
              % (nm, np.median(v), np.percentile(v, 90), len(v)))
# 有多少帧存在「恰好一个组合差 < 0.02 且其余都 > 0.04」
n_uniq = 0
n_tot = 0
for c, d in zip(per, S):
    if sum(support_state(d['t']).values()) != 2:
        continue
    zl = sorted(x['Zh'] for x in c if x['leg'] == 'L')
    zr = sorted(x['Zh'] for x in c if x['leg'] == 'R')
    if len(zl) < 2 or len(zr) < 2:
        continue
    n_tot += 1
    ds = [abs(a - b) for a in zl for b in zr]
    good = [x for x in ds if x < 0.02]
    bad = [x for x in ds if x > 0.04]
    if len(good) == 1 and len(bad) == 3:
        n_uniq += 1
print('    能靠「两腿一致」唯一确定分支的帧：%d / %d' % (n_uniq, n_tot))

# ------------------------------------------------------------------
# §3 垂心相对踩地踝的偏移 —— 能否定分支
#     走步时垂心应在支撑脚附近（单支撑中期垂心过支撑脚上方）
# ------------------------------------------------------------------
print('\n=== §3 垂心相对踩地踝的偏移（分支选择判据候选）===')
for tag, pick in (('低分支', 0), ('高分支', -1)):
    offs = []
    for c, d in zip(per, S):
        st = support_state(d['t'])
        if sum(st.values()) != 1 or len(c) < 2:
            continue
        foot = 'L' if st['L'] else 'R'
        key = 'anL' if foot == 'L' else 'anR'
        zs = sorted(x['Zh'] for x in c)
        z = zs[pick]
        g = at_z(d['hipM'][0], d['hipM'][1], z)
        a = at_z(d[key][0], d[key][1], ZA)
        offs.append((g[0] - a[0], g[1] - a[1]))
    offs = np.array(offs)
    if len(offs):
        r = np.hypot(offs[:, 0], offs[:, 1])
        print('  %s：垂心−支撑踝 水平距 中位 %.3f m（p10 %.3f / p90 %.3f）；'
              'ΔY 中位 %+.3f，ΔX 中位 %+.3f'
              % (tag, np.median(r), np.percentile(r, 10), np.percentile(r, 90),
                 np.median(offs[:, 1]), np.median(offs[:, 0])))

# ------------------------------------------------------------------
# §4 步长一致性：垂心轨迹的步长 vs 踩地踝的步长（实测 0.556 m）
# ------------------------------------------------------------------
print('\n=== §4 步长一致性检验（踩地踝实测平均 0.556 m，6 步）===')
for tag, pick in (('低分支', 0), ('高分支', -1), ('DP 混合', None)):
    Gs, ts = [], []
    for c, d in zip(per, S):
        if not c:
            continue
        zs = sorted(x['Zh'] for x in c)
        if pick is None:
            continue
        Gs.append(at_z(d['hipM'][0], d['hipM'][1], zs[pick]))
        ts.append(d['t'])
    if not Gs:
        continue
    Gs, ts = np.array(Gs), np.array(ts)
    tot = float(np.hypot(*(Gs[-1][:2] - Gs[0][:2])))
    print('  %s：垂心首尾位移 %.3f m → 平均步长 %.3f m（踩地踝实测 0.556 m）'
          % (tag, tot, tot / 6.0))

# ------------------------------------------------------------------
# §5 踝的图像位移 vs 地面读数位移 —— 支撑脚在图像上也在动，量级多少
# ------------------------------------------------------------------
print('\n=== §5 支撑脚在图像上也在动（解释 §1 首尾位移判据为何失效）===')
for key in ('anL', 'anR'):
    v = []
    for foot, a0, a1 in RUNS:
        a = [d for d in S if a0 <= d['t'] <= a1 and d[key]]
        if len(a) < 4:
            continue
        p = np.array([d[key] for d in a])
        v.append(float(np.hypot(*(p[-1] - p[0])) * VID_W))
    print('  %s：标注支撑段内首尾图像位移 中位 %.1f px（%d 段）'
          % (key, np.median(v) if v else float('nan'), len(v)))
