# -*- coding: utf-8 -*-
"""手臂污染 / 皮肤色 / M1 到底切掉多宽一圈（2026-12-10 00:0x）

用户四条反驳的量化取证（全部离线，只读 npz + pose_tracks，不解视频）：

(1)「用吴的手臂和其他人比一下，每个人肤色本来应该基本一样」
    → 每人农场（farm=前臂）三段的中位 (L,a,b)，两两距离；再看本人 L/R 不对称。
      顺带把 uarm（上臂）跟 torso（躯干）比、跟自己的 farm 比：
      uarm≈torso 且 uarm≫farm ⇒ 那是短袖布料；uarm 既不像 torso 又不像 farm ⇒ 才叫污染。

(2)「你怎么抠出手臂？抠不好就被躯干污染」
    → 手臂掩膜不是分割出来的，是**骨架两点连线 + 固定宽度**（半宽 = 0.09×框宽）。
      量两件事：① 这个固定宽度比真手臂粗多少；② 上臂/前臂胶囊与躯干四边形在几何上重叠多少。
      重叠 = 该段颜色里混进了躯干像素的**几何通道**。

(3)「具体多宽的一圈像素？这一圈不是边界几个像素 + 很宽背景吗？为什么有收益？」
    → 用 na（胶囊总像素）与 ni（人形掩膜内像素）直接算：被切掉的比例、
      以及折算成「每侧切掉多少 px」= (na-ni)/(2×段长)。
      收益判据：M0 与 M1 的段颜色差 |Δ(L,a,b)| 中位/最大——差得多才有收益，差得少就是白折腾。
"""
import json
from pathlib import Path
from itertools import combinations

import numpy as np

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0

z = np.load(ROOT / 'sig' / ('chroma_lab3_%s.npz' % VAR), allow_pickle=True)
META, NA, NI, MA3, MI3, CN = z['meta'], z['na'], z['ni'], z['ma3'], z['mi3'], z['cn']
NAMES = [str(x) for x in z['names']]
NS = len(NAMES)
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int)
who = META[:, 3].astype(int)
bwp = META[:, 6].astype(np.float32); bhp = META[:, 7].astype(np.float32)

LB = json.load(open(ROOT / 'labels' / ('identity_labels_%s.json' % VAR), encoding='utf-8'))['data']
HN = list(LB['names'])
PT = json.load(open(ROOT / 'sig' / ('pose_tracks_%s.json' % VAR), encoding='utf-8'))
ROWS = PT['rows']

IDX = {nm: j for j, nm in enumerate(NAMES)}
ALLWHO = sorted(set(who.tolist()))
print('样本 %d / 人 %d / 段名 %d' % (len(frame), len(ALLWHO), NS))
print()

# ---------- 每人每段的中位颜色（M0，跨帧中位数） ----------
def person_seg_med(w, nm):
    j = IDX[nm]
    s = (who == w) & (NA[:, j] >= 1) & (CN[:, j] > 0)
    if s.sum() == 0:
        return None, 0
    return np.median(MA3[s, j, :], 0), int(s.sum())


def med_of(w, names):
    vs = []
    for nm in names:
        v, _ = person_seg_med(w, nm)
        if v is not None:
            vs.append(v)
    return (np.median(np.stack(vs), 0) if vs else None), len(vs)


ARM_U = ['uarm%s%d' % (s, j) for s in 'LR' for j in range(3)]
ARM_F = ['farm%s%d' % (s, j) for s in 'LR' for j in range(3)]
TORSO = ['torso%d' % j for j in range(4)]
LEG_T = ['thigh%s%d' % (s, j) for s in 'LR' for j in range(3)]
LEG_S = ['shin%s%d' % (s, j) for s in 'LR' for j in range(3)]
SHOE = ['foot%s%d' % (s, j) for s in 'LR' for j in range(2)]


def d3(u, v):
    return float(np.sqrt(((np.asarray(u) - np.asarray(v)) ** 2).sum()))


print('=' * 96)
print('表 1  每人各部位中位颜色（L, a, b）。L=亮度 0~255，a 正=偏红，b 正=偏黄')
print('=' * 96)
print('%-8s %-18s %-18s %-18s %-18s %-18s' % ('姓名', '躯干 torso', '上臂 uarm', '前臂 farm', '大腿 thigh', '小腿 shin'))
TAB = {}
for w in ALLWHO:
    t, _ = med_of(w, TORSO); u, _ = med_of(w, ARM_U); f, _ = med_of(w, ARM_F)
    lt, _ = med_of(w, LEG_T); ls, _ = med_of(w, LEG_S)
    TAB[w] = dict(torso=t, uarm=u, farm=f, thigh=lt, shin=ls)
    fmt = lambda v: '(%5.1f,%5.1f,%5.1f)' % tuple(v) if v is not None else '—'
    print('%-8s %s %s %s %s %s' % (HN[w], fmt(t), fmt(u), fmt(f), fmt(lt), fmt(ls)))
print()

print('=' * 96)
print('表 2  上臂到底像什么？（d = LAB 欧氏距离，单位≈人眼可辨的 2~3）')
print('=' * 96)
print('%-8s %8s %8s %8s   %s' % ('姓名', 'd(上臂,躯干)', 'd(上臂,前臂)', 'd(前臂,躯干)', '判读'))
for w in ALLWHO:
    T = TAB[w]
    du_t = d3(T['uarm'], T['torso']); du_f = d3(T['uarm'], T['farm']); df_t = d3(T['farm'], T['torso'])
    if du_t <= 8:
        verdict = '上臂≈躯干同色 ⇒ 短袖/同色布（正常）'
    elif du_t <= 22:
        verdict = '上臂半混：一半布一半别的'
    else:
        verdict = '上臂与躯干差很远 ⇒ 管壁溢出（背景/别的部位）'
    print('%-8s %8.1f %8.1f %8.1f   %s' % (HN[w], du_t, du_f, df_t, verdict))
print()

print('=' * 96)
print('表 3  肤色是不是「基本一样」：六人前臂两两距离 + 本人左右不对称')
print('=' * 96)
print('        ' + ''.join('%9s' % HN[w] for w in ALLWHO))
for a in ALLWHO:
    row = '%-8s' % HN[a]
    for b in ALLWHO:
        row += '%9.1f' % d3(TAB[a]['farm'], TAB[b]['farm'])
    print(row)
print()
print('%-8s %10s %10s %10s' % ('姓名', '左前臂L', '右前臂R', '左右差'))
for w in ALLWHO:
    vl, _ = med_of(w, ['farmL%d' % j for j in range(3)])
    vr, _ = med_of(w, ['farmR%d' % j for j in range(3)])
    print('%-8s %10.1f %10.1f %10.1f' % (HN[w], vl[0], vr[0], d3(vl, vr)))
print()
print('（左右差 > 12 说明有一侧的直线掩膜落到了衣服/背景上，同一部位两侧不该差这么多）')
print()

# ---------- 几何：胶囊多粗、与躯干重叠多少 ----------
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16
KP_OK = 0.30


def kp_xy(e):
    kp = e.get('kpts') or []
    return {i: np.array([kp[i][0] * VW, kp[i][1] * VH], float) for i in range(17)
            if i < len(kp) and kp[i][2] >= KP_OK}


def tube(px, py, halfw, length, area_px=1.0):
    """把胶囊近似成矩形，返回 (u,v) 沿法向的一维占用；这里只用解析重叠面积。"""
    raise NotImplementedError


def seg_poly(p0, p1, halfw, n=24):
    """胶囊 → 多边形（矩形两端各加半圆，用 12 边形近似）"""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    v = p1 - p0
    L = float(np.hypot(*v))
    if L < 1e-6:
        return None, 0.0
    u = v / L
    nrm = np.array([-u[1], u[0]])
    pts = []
    ang = np.linspace(-np.pi / 2, np.pi / 2, n // 2)
    for a in ang:  # p1 端
        pts.append(p1 + halfw * (np.cos(a) * u + np.sin(a) * nrm))
    ang = np.linspace(np.pi / 2, 3 * np.pi / 2, n // 2)
    for a in ang:  # p0 端
        pts.append(p0 + halfw * (np.cos(a) * u + np.sin(a) * nrm))
    return np.array(pts), L


def poly_area(P):
    if P is None:
        return 0.0
    x, y = P[:, 0], P[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def clip_area(P, Q):
    """ Sutherland-Hodgman 多边形裁剪，返回交面积（像素²）"""
    if P is None or Q is None:
        return 0.0
    out = [tuple(p) for p in P]
    Q = [tuple(q) for q in Q]
    # 保证 Q 逆时针
    a = 0.0
    for i in range(len(Q)):
        x1, y1 = Q[i]; x2, y2 = Q[(i + 1) % len(Q)]
        a += x1 * y2 - x2 * y1
    if a < 0:
        Q = Q[::-1]
    for i in range(len(Q)):
        if not out:
            return 0.0
        x1, y1 = Q[i]; x2, y2 = Q[(i + 1) % len(Q)]
        ex, ey = x2 - x1, y2 - y1

        def inside(p):
            return ex * (p[1] - y1) - ey * (p[0] - x1) >= 0

        def inter(p, q):
            dx, dy = q[0] - p[0], q[1] - p[1]
            den = ex * dy - ey * dx
            if abs(den) < 1e-12:
                return q
            t = (ex * (y1 - p[1]) - ey * (x1 - p[0])) / -den
            return (p[0] + t * dx, p[1] + t * dy)

        new = []
        for j in range(len(out)):
            p = out[j]; q = out[(j + 1) % len(out)]
            pi, qi = inside(p), inside(q)
            if pi:
                new.append(p)
                if not qi:
                    new.append(inter(p, q))
            elif qi:
                new.append(inter(p, q))
        out = new
    if len(out) < 3:
        return 0.0
    P2 = np.array(out)
    x, y = P2[:, 0], P2[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# 抽样帧：均匀取 600 帧
nf = len(ROWS)
sample_frames = np.unique(np.linspace(0, nf - 1, 600).astype(int))
rec = []      # (who, kind, halfw, L, area, ov_torso, ov_self)
n_det = 0
for n in sample_frames:
    r = ROWS[n]
    for e in r['dets']:
        P = kp_xy(e)
        bb = e.get('bbox')
        if not bb or len(bb) < 4 or len(P) < 17:
            continue
        bwp_ = (bb[2] - bb[0]) * VW
        bhp_ = (bb[3] - bb[1]) * VH
        if bwp_ < 8 or bhp_ < 20:
            continue
        # 这个检测属于谁（用 npz 的 frame+tid 找）
        sel = (frame == n) & (tid == e['id'])
        if not sel.any():
            continue
        w_ = int(who[sel][0])
        r_half = max(3, int(round(bwp_ * 0.09)))
        tors = None
        if all(i in P for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
            tp = []
            for j, (t0, t1) in enumerate(((0, .25), (.25, .5), (.5, .75), (.75, 1))):
                a0 = P[SHO_L] + (P[HIP_L] - P[SHO_L]) * t0
                b0 = P[SHO_R] + (P[HIP_R] - P[SHO_R]) * t0
                a1 = P[SHO_L] + (P[HIP_L] - P[SHO_L]) * t1
                b1 = P[SHO_R] + (P[HIP_R] - P[SHO_R]) * t1
                tp.append(np.array([a0, b0, b1, a1]))
            tors = tp
        n_det += 1
        # 上臂 / 前臂
        for kind, (a, b) in (('uarm', ((SHO_L, ELB_L), (SHO_R, ELB_R))),
                             ('farm', ((ELB_L, WRI_L), (ELB_R, WRI_R))),
                             ('thigh', ((HIP_L, KNE_L), (HIP_R, KNE_R))),
                             ('shin', ((KNE_L, ANK_L), (KNE_R, ANK_R)))):
            for (ka, kb) in (a, b):
                if ka not in P or kb not in P:
                    continue
                cap, Lb = seg_poly(P[ka], P[kb], r_half)
                if cap is None:
                    continue
                ar = poly_area(cap)
                ov = 0.0
                if tors is not None and kind in ('uarm', 'farm'):
                    ov = sum(clip_area(cap, Q) for Q in tors)
                rec.append((w_, kind, r_half, Lb, ar, ov))
print('几何抽样：%d 帧 / %d 个检测 / %d 个肢体段' % (len(sample_frames), n_det, len(rec)))
print()

print('=' * 96)
print('表 4  手臂掩膜是「骨架连线 + 固定宽度」，宽度 = 0.09×框宽（两侧各 0.09 框宽）')
print('=' * 96)
for kind in ('uarm', 'farm', 'thigh', 'shin'):
    sub = [x for x in rec if x[1] == kind]
    if not sub:
        continue
    hw = np.array([x[2] for x in sub]); Lb = np.array([x[3] for x in sub])
    ar = np.array([x[4] for x in sub]); ov = np.array([x[5] for x in sub])
    print('%-6s 半宽 %4.1f px（全宽 %4.1f）/ 段长中位 %5.1f px / 面积中位 %6.0f px² / 与躯干四边形重叠 %5.1f%%（该段像素的）'
          % (kind, np.median(hw), 2 * np.median(hw), np.median(Lb), np.median(ar),
             100.0 * np.median(ov / np.maximum(ar, 1))))
print()
print('按人看上臂/前臂与躯干的重叠比例（中位）：')
print('%-8s %12s %12s %12s %12s' % ('姓名', '上臂∩躯干', '前臂∩躯干', '上臂半宽px', '框高中位'))
for w in ALLWHO:
    out = []
    for kind in ('uarm', 'farm'):
        sub = [x for x in rec if x[0] == w and x[1] == kind]
        if sub:
            out.append(100 * np.median([x[5] / max(x[4], 1) for x in sub]))
        else:
            out.append(float('nan'))
    sub = [x for x in rec if x[0] == w and x[1] == 'uarm']
    print('%-8s %11.1f%% %11.1f%% %12.1f %12.1f'
          % (HN[w], out[0], out[1], np.median([x[2] for x in sub]) if sub else np.nan,
             np.median(bhp[who == w]) if (who == w).any() else np.nan))
print()

print('=' * 96)
print('表 5  M1 到底切掉多少：na=胶囊像素、ni=人形掩膜内像素（全样本，M1 口径 ni≥15 才算）')
print('=' * 96)
print('%-6s %10s %10s %12s %14s %12s' % ('段', '胶囊px', '人形内px', '切掉比例', '每侧切掉 px', 'M0/M1 色差'))
KIND_OF = {}
for nm in NAMES:
    base = nm.rstrip('0123456789')
    KIND_OF[nm] = base[:4] if base.startswith('torso') else base
for kind in ('torso', 'uarm', 'farm', 'thigh', 'shin', 'foot', 'head'):
    js = [j for j, nm in enumerate(NAMES) if nm.startswith(kind)]
    m = (NA[:, js] > 0) & (NI[:, js] > 0)
    if not m.any():
        continue
    na_m = NA[:, js][m].astype(float); ni_m = NI[:, js][m].astype(float)
    # 段长：用框高近似（肢体段总长 ≈ 0.2~0.3 框高，这里只给个量级）
    cut = 1.0 - ni_m.sum() / na_m.sum()
    # 每侧宽度：面积差 / (2×等效长)，等效长 用 na/(2r) 反推
    r_px = np.repeat([max(3, round(b * 0.09)) for b in bwp], NS)[:, None]
    r_sel = np.broadcast_to(r_px, NA.shape)[:, js][m]
    L_eq = na_m / np.maximum(2 * r_sel, 1)
    dpx = (na_m - ni_m) / np.maximum(2 * L_eq, 1)
    dab = np.abs(MA3[:, js][:, :, 1:] - MI3[:, js][:, :, 1:]).max(2)[m]
    dl = np.abs(MA3[:, js][:, :, 0] - MI3[:, js][:, :, 0])[m]
    dmax = np.median(np.maximum(dab, dl))
    print('%-6s %10.0f %10.0f %11.1f%% %14.1f %12.2f'
          % (kind, np.median(na_m), np.median(ni_m), 100 * cut, np.median(dpx), dmax))
print()
print('（「每侧切掉 px」= (胶囊面积−人形内面积)/(2×等效段长)；「M0/M1 色差」= 同段两版 (L,a,b) 的最大分量差中位）')
