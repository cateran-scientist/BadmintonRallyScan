# 只读：重新检验「腿长 / 髋高绝对值能不能定住」。
#
# 上一轮（_t_com_fit.py）的理由是「三段腿长 0.90/0.70/0.82 差太多，不可能」——这个理由是错的：
# 三段是 #1 / #37 / #29 三个不同的人，腿长本来就不该相同。
# 正确的判据是：**同一个人腿长是常数**，所以要看
#   ① 打分（两腿髋高一致性）在网格上平不平 —— 平 = 判不出腿长；
#   ② 把同一段切成前后两半，各自最优腿长是否一致 —— 不一致 = 判不出；
#   ③ 髋高对腿长假设的敏感度 —— 差 5 cm 腿长，髋高差多少、地面纵深差多少；
#   ④ 物理约束：髋高不能超过「腿长 + 踝高」（腿伸直是上限）。
#
# 相机与数据装载直接 exec _t_com_fit.py 的公共前缀，保证与之前完全同一套几何。
import math
from pathlib import Path

import numpy as np

ROOT = Path('P:/tracknet')
src = (ROOT / '_t_com_fit.py').read_text(encoding='utf-8').split('\n')
cut = next(i for i, ln in enumerate(src) if ln.startswith('SEGS = ('))
G = {'__name__': '_shared'}
exec('\n'.join(src[:cut]), G)

C = G['C']
ZA = G['ZA']
ROWS = G['ROWS']
seg = G['seg']
chain_candidates = G['chain_candidates']
cross_leg_agreement = G['cross_leg_agreement']
at_z = G['at_z']
fmt = G['fmt']

SEGS = (('A 走 6 步', 1, 15.04, 18.60),
        ('B 蹬跨步', 37, 93.80, 94.80),
        ('C 向后双脚起跳', 29, 88.60, 89.60))

GRID = [(round(a, 2), round(b, 2))
        for a in np.arange(0.34, 0.561, 0.02)
        for b in np.arange(0.34, 0.561, 0.02)]


def scan(S):
    """返回 [(agree, Ls, Lt, nfr, nboth, zh_med)]，只保留有解帧 ≥ 50% 的组合。"""
    out = []
    for Ls, Lt in GRID:
        cp = [chain_candidates(d, Ls, Lt) for d in S]
        nfr = sum(1 for c in cp if c)
        if nfr < len(S) * 0.5:
            continue
        med, nboth = cross_leg_agreement(cp)
        zs = []
        for cs in cp:
            if not cs:
                continue
            v = sorted(c[0] for c in cs)
            zs.append(v[len(v) // 2])
        out.append((med, Ls, Lt, nfr, nboth,
                    float(np.median(zs)) if zs else float('nan')))
    return out


def q(v, p):
    v = [x for x in v if x == x]
    return float(np.percentile(v, p)) if v else float('nan')


print('相机中心 C = (%.2f, %.2f, %.2f) m；踝高 z_a = %.2f m'
      % (C[0], C[1], C[2], ZA))

for name, tid, t0, t1 in SEGS:
    S = seg(tid, t0, t1)
    print('\n=== %s：#%d，%s ~ %s，%d 帧 ==='
          % (name, tid, fmt(S[0]['t']), fmt(S[-1]['t']), len(S)))
    rows = scan(S)
    if not rows:
        print('  ★ 没有可行组合')
        continue
    rows.sort()
    ag = [r[0] for r in rows]
    zh = [r[5] for r in rows]
    print('  ① 打分平坦度：可行组合 %d 个；两腿髋高差中位 最好 %.3f / p50 %.3f / 最差 %.3f m'
          % (len(rows), ag[0], q(ag, .5), ag[-1]))
    print('     最好 %.1f 倍于中位 → %s'
          % (q(ag, .5) / ag[0] if ag[0] > 0 else float('inf'),
             '有区分度' if ag[0] > 0 and q(ag, .5) / ag[0] > 1.5 else '★ 几乎没区分度'))
    print('     髋高随腿长假设的范围：%.3f ~ %.3f m（跨度 %.3f m）'
          % (min(zh), max(zh), max(zh) - min(zh)))
    print('     两腿候选都有的帧数：最好组合 %d 帧 / 共 %d 帧'
          % (rows[0][4], len(S)))

    # ② 前后半段各自最优腿长
    h = len(S) // 2
    for tag, sub in (('前半', S[:h]), ('后半', S[h:])):
        rr = scan(sub)
        if not rr:
            print('  ② %s：无可行组合' % tag)
            continue
        rr.sort()
        print('  ② %s（%d 帧）最优：Ls=%.2f Lt=%.2f（合计 %.2f m），髋高中位 %.3f m，一致性 %.3f'
              % (tag, len(sub), rr[0][1], rr[0][2], rr[0][1] + rr[0][2], rr[0][5], rr[0][0]))

    # ③ 髋高对腿长的敏感度（固定 Ls=Lt）
    print('  ③ 腿长假设 → 髋高 / 重心垂心纵深（A 段首尾位移）')
    base = None
    for L in (0.70, 0.78, 0.86, 0.94, 1.02):
        Ls = Lt = L / 2
        cp = [chain_candidates(d, Ls, Lt) for d in S]
        Zh = []
        for cs in cp:
            if not cs:
                Zh.append(None)
                continue
            v = sorted(c[0] for c in cs)
            Zh.append(min(cs, key=lambda c: abs(c[0] - v[len(v) // 2]))[0])
        Gs = [at_z(d['hipM'][0], d['hipM'][1], z) for d, z in zip(S, Zh) if z is not None]
        if not Gs:
            continue
        Gs = np.array(Gs)
        dy = Gs[-1][1] - Gs[0][1]
        n_ok = sum(1 for z in Zh if z is not None)
        over = sum(1 for z in Zh if z is not None and z > L + ZA)
        print('     腿长 %.2f m：髋高中位 %.3f m（%d/%d 帧有解），纵深首尾位移 %+.2f m，'
              '髋高超过「腿长+踝高」的帧 %d'
              % (L, float(np.median([z for z in Zh if z is not None])), n_ok, len(S),
                 dy, over))
        if base is None:
            base = (L, float(np.median([z for z in Zh if z is not None])), dy)

    # ④ 物理上限：髋高 ≤ 腿长 + 踝高
    print('  ④ 物理上限（髋高 ≤ 腿长 + 踝高）把可行组合砍掉多少：')
    keep = [r for r in rows if r[5] <= r[1] + r[2] + ZA + 1e-6]
    print('     保留 %d / %d 个组合' % (len(keep), len(rows)))
    if keep:
        keep.sort()
        print('     约束后最优：Ls=%.2f Lt=%.2f（合计 %.2f m），髋高 %.3f m，一致性 %.3f'
              % (keep[0][1], keep[0][2], keep[0][1] + keep[0][2], keep[0][5], keep[0][0]))
