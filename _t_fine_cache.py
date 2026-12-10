# -*- coding: utf-8 -*-
"""细粒度几何段缓存（2026-12-10 12:1x）

用户：「28 段分别是什么？躯干 6 段，大腿 6 段，小腿 8 段，脚 3 段。分别用白化欧氏和白化角度试一下」

为了不必每换一次分段就重解一遍视频，这里**一次解码、按最细粒度落盘**：

    torso      24 带（肩→髋 之间按比例等分）
    thigh L/R  24 带/侧（髋→膝 胶囊，半径 0.09×框宽）
    shin  L/R  24 带/侧（膝→踝 胶囊，同半径）
    foot  L/R  12 带/侧（踝点矩形盒，半宽 0.06×框宽，纵向 12 条）

合计 144 个「细带」。任何较粗的分段（躯干 k 段、大腿 k 段/侧、小腿 k 段/侧、脚 k 段/侧）
都等于把相邻细带按**像素数加权平均**合并 —— 因为细带互不相交、且为粗段的严格划分，
所以合并后的均值与「直接在该粗段上求像素均值」**数学上相同**（不是近似）。

细带支持的分法：24 → {1,2,3,4,6,8,12,24}，12 → {1,2,3,4,6,12}。
本轮要试的躯干6 / 大腿6 / 小腿8 / 脚3 全部支持。

口径与 M0 一致：段内**全部**像素，不与人形掩膜求交；每帧每段取像素均值（L,a,b，去 128 偏移）。
本脚本不解姿态模型、不做解析，只解码 + LAB + 分带统计。
"""
import json
import sys
from pathlib import Path

import numpy as np
import cv2

import _t_paths as P

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VIDEO = P.VIDEO
VW, VH = 1920.0, 1080.0
MIN_CONF = 0.30
MIN_PX = 8

NOSE, EYE_L, EYE_R, EAR_L, EAR_R = 0, 1, 2, 3, 4
SHO_L, SHO_R, ELB_L, ELB_R, WRI_L, WRI_R = 5, 6, 7, 8, 9, 10
HIP_L, HIP_R, KNE_L, KNE_R, ANK_L, ANK_R = 11, 12, 13, 14, 15, 16

NF_T = 24      # 躯干细带
NF_L = 24      # 大腿 / 小腿 细带（每侧）
NF_F = 12      # 脚 细带（每侧）

FNAMES = ['torso%d' % j for j in range(NF_T)]
for _b in ('thigh', 'shin'):
    for _s in ('L', 'R'):
        for _j in range(NF_L):
            FNAMES.append('%s%s%d' % (_b, _s, _j))
for _s in ('L', 'R'):
    for _j in range(NF_F):
        FNAMES.append('foot%s%d' % (_s, _j))
NF = len(FNAMES)

OFF = np.array([0.0, 128.0, 128.0], np.float32)


def lerp(p, q, t):
    return (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)


def fine_vals(lab, e, x0, y0, w, h):
    """返回 (NF,3) 每细带的像素均值（LAB 去偏移）+ (NF,) 像素数；无效带为 nan / 0。"""
    kp = e.get('kpts') or []
    bb = e.get('bbox')
    if len(kp) < 17 or not bb or len(bb) < 4:
        return None, None
    bw = (bb[2] - bb[0]) * VW
    bh = (bb[3] - bb[1]) * VH
    if bw < 8 or bh < 20:
        return None, None
    Pt = {}
    for i in range(17):
        if kp[i][2] >= MIN_CONF:
            Pt[i] = (kp[i][0] * VW - x0, kp[i][1] * VH - y0)

    acc = np.zeros((NF, 3), np.float64)
    cnt = np.zeros(NF, np.int64)
    labf = lab.astype(np.float32)

    def take(idx, mask):
        if not mask.any():
            return
        px = labf[mask][:, :3]
        np.add.at(acc, idx, px)
        np.add.at(cnt, idx, 1)

    # ---- 躯干：24 个梯形。相邻梯形共享边界，fillPoly 会把边界像素数两遍，所以用
    #      「先到先得」的已分配掩膜扣掉，保证 24 个细带互不相交（否则 24 段会比 8 段多算 20% 边界像素）----
    if all(i in Pt for i in (SHO_L, SHO_R, HIP_L, HIP_R)):
        assigned = np.zeros((h, w), bool)
        for j in range(NF_T):
            t0, t1 = j / float(NF_T), (j + 1) / float(NF_T)
            poly = np.array([lerp(Pt[SHO_L], Pt[HIP_L], t0), lerp(Pt[SHO_R], Pt[HIP_R], t0),
                             lerp(Pt[SHO_R], Pt[HIP_R], t1), lerp(Pt[SHO_L], Pt[HIP_L], t1)], np.int32)
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [poly], 1)
            mb = m.astype(bool) & ~assigned
            assigned |= mb
            take(np.full(int(mb.sum()), j), mb)

    # ---- 大腿 / 小腿：与 4 段版同一几何（cv2.line 圆头胶囊），按轴向参数 t 切成 24 细带 ----
    # 关键：整条腿只画「一条」粗线。4 段版是逐段画线，但同一直线上相邻段的圆头端帽互相覆盖，
    #       并集与「整条画一条」完全相同（已用像素数核对），所以这里一条线 + 按 t 分带 = 严格等价。
    r = max(3, int(round(bw * 0.09)))
    for base, aL, bL, aR, bR in (('thigh', HIP_L, KNE_L, HIP_R, KNE_R),
                                 ('shin', KNE_L, ANK_L, KNE_R, ANK_R)):
        for side, a, b in (('L', aL, bL), ('R', aR, bR)):
            if a not in Pt or b not in Pt:
                continue
            ax, ay = Pt[a]; bx, by = Pt[b]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 < 4:
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.line(m, (int(round(ax)), int(round(ay))),
                     (int(round(bx)), int(round(by))), 1, thickness=2 * r)
            ys, xs = np.nonzero(m)
            if len(ys) < MIN_PX:
                continue
            t = ((xs - ax) * dx + (ys - ay) * dy) / L2
            band = np.clip((t * NF_L).astype(np.int32), 0, NF_L - 1)
            off_j = FNAMES.index('%s%s0' % (base, side))
            px = labf[ys, xs][:, :3]
            np.add.at(acc, off_j + band, px)
            np.add.at(cnt, off_j + band, 1)

    # ---- 脚：踝点矩形盒，纵向 12 条（边界取整后共享，不重叠）----
    rf = max(3, int(round(bw * 0.06)))
    ybot = bb[3] * VH - y0
    for side, a in (('L', ANK_L), ('R', ANK_R)):
        if a not in Pt:
            continue
        ax, ay = Pt[a]
        y_a = ay - 1.3 * rf
        y_b = min(ay + 1.8 * rf, ybot)
        if y_b - y_a < NF_F:
            y_b = y_a + NF_F
        xa, xb = int(round(ax - rf)), int(round(ax + rf))
        if xb - xa < 2:
            continue
        off_j = FNAMES.index('foot%s0' % side)
        bs = [int(round(y_a + (y_b - y_a) * j / float(NF_F))) for j in range(NF_F + 1)]
        for j in range(NF_F):
            iy0 = max(0, bs[j]); iy1 = min(h, bs[j + 1])
            if iy1 - iy0 < 1:
                continue
            m = np.zeros((h, w), bool)
            m[iy0:iy1, max(0, xa):xb] = True
            take(np.full(int(m.sum()), off_j + j), m)

    v = np.full((NF, 3), np.nan, np.float32)
    ok = cnt >= MIN_PX
    v[ok] = (acc[ok] / cnt[ok, None]).astype(np.float32) - OFF
    return v, cnt.astype(np.int32)


def main():
    z0 = np.load(P.cache(VAR, 'chroma_lab3'), allow_pickle=True)
    M0 = z0['meta']
    print('基准样本 %d（chroma_lab3），细带 %d 个' % (len(M0), NF))
    frame0 = M0[:, 0].astype(int); tid0 = M0[:, 1].astype(int)
    per_frame = {}
    for k in range(len(frame0)):
        per_frame.setdefault(int(frame0[k]), []).append(k)

    PT = json.load(open(P.pose_json(VAR), encoding='utf-8'))
    ROWS = PT['rows']
    LIM = int(sys.argv[sys.argv.index('--frames') + 1]) if '--frames' in sys.argv else len(ROWS)

    cap = cv2.VideoCapture(str(VIDEO))
    F = np.full((len(M0), NF, 3), np.nan, np.float32)
    FN = np.zeros((len(M0), NF), np.int32)
    QC = np.zeros((len(M0), 3), np.float32)      # 框高、框宽、有效细带数
    done = np.zeros(len(M0), bool)

    n = 0
    while n < min(len(ROWS), LIM):
        ok, fr = cap.read()
        if not ok:
            break
        ks = per_frame.get(n)
        if ks:
            lab_full = None
            for k in ks:
                t = int(tid0[k])
                e = None
                for x in ROWS[n]['dets']:
                    if x['id'] == t:
                        e = x; break
                if e is None:
                    continue
                bb = e.get('bbox')
                if not bb or len(bb) < 4:
                    continue
                bw = (bb[2] - bb[0]) * VW; bh = (bb[3] - bb[1]) * VH
                cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
                side = max(bw, bh) * 1.25
                x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
                x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                if lab_full is None:
                    lab_full = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
                lab = lab_full[y0:y1, x0:x1]
                ch, cw = lab.shape[:2]
                v, c = fine_vals(lab, e, x0, y0, cw, ch)
                if v is None:
                    continue
                F[k] = v; FN[k] = c
                QC[k] = [bh, bw, float(int((c >= MIN_PX).sum()))]
                done[k] = True
        n += 1
        if n % 500 == 0:
            print('  帧 %d / %d，样本 %d' % (n, len(ROWS), int(done.sum())), flush=True)
    cap.release()

    OUT = P.out('fine_seg_%s.npz' % VAR)
    np.savez_compressed(OUT, f=F, fn=FN, qc=QC, done=done, meta=M0,
                        fnames=np.array(FNAMES), nf_t=NF_T, nf_l=NF_L, nf_f=NF_F, var=VAR)
    print('已写', OUT.name, '样本 %d / 应做 %d' % (int(done.sum()), len(M0)))
    q = QC[done]
    print('框高 中位 %d；有效细带 中位 %d / %d' % (np.median(q[:, 0]), np.median(q[:, 2]), NF))
    for part, rng in (('躯干', range(0, NF_T)),
                      ('大腿L', range(NF_T, NF_T + NF_L)), ('大腿R', range(NF_T + NF_L, NF_T + 2 * NF_L)),
                      ('小腿L', range(NF_T + 2 * NF_L, NF_T + 3 * NF_L)),
                      ('小腿R', range(NF_T + 3 * NF_L, NF_T + 4 * NF_L)),
                      ('脚L', range(NF_T + 4 * NF_L, NF_T + 4 * NF_L + NF_F)),
                      ('脚R', range(NF_T + 4 * NF_L + NF_F, NF))):
        idx = list(rng)
        cov = 100.0 * float((FN[done][:, idx] >= MIN_PX).mean())
        print('  %-6s 细带 %2d 个，有效比例 %.0f%%' % (part, len(idx), cov))


if __name__ == '__main__':
    main()
