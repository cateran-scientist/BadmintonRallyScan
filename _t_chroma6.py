"""色度认人 v6：一次运行内完成「追踪 → 取色 → 配对 → 评估」，避免缓存 ID 错位。

背景：v4/v5 拿 sig/chroma_kp.json 里的配对表（另一次追踪的 ID）去查新追踪的键，
对不上；且 v5 一开始用了 640×360 去取 1920×1080 的像素，整批数字作废。

本脚本一次跑完：
1. 追踪（gap_plain=8 / MAX_GAP_OCC=30，与前端一致）
2. 按当前追踪自动找出「断轨后换号」那一例（不写死 #4/#5）
3. 解码想要的帧，算 4 种取法：
   - kp_t4     躯干 4 点(5,6,11,12) 的 (a,b) 拼成 8 维向量
   - kp_t4_ang 躯干 4 点逐点夹角再平均（v2 的做法，留作对照）
   - strip_t   肩→髋 的衣服带，竖向 16 行均值，整体 L2 归一化
   - strip_f   头顶→脚 的整条竖线，同上
4. 同一人跨帧 / 不同人同帧的角度分布 + 关键案例排序
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2                 # noqa: E402
import rally_stream as rs  # noqa: E402
import _t_gap_story as S   # noqa: E402

VW, VH = 1920, 1080        # 视频真实分辨率
NB = 16                    # 竖线条数
KP_T4 = (5, 6, 11, 12)
KP_SH = (5, 6)
CACHE = ROOT / 'sig' / 'chroma_v6.npz'
KPF = 2                    # 关键点取 (2*KPF+1)^2 中值


def kp_chroma(lab, kp):
    """返回 {k: (a,b,conf)}，取点周围 5×5 中值（比单像素抗噪）。"""
    out = {}
    for k in range(min(17, len(kp))):
        x, y, c = kp[k][0] * VW, kp[k][1] * VH, kp[k][2]
        if c < 0.2:
            continue
        xi, yi = int(round(x)), int(round(y))
        if xi < KPF or yi < KPF or xi >= VW - KPF or yi >= VH - KPF:
            continue
        pt = lab[yi - KPF:yi + KPF + 1, xi - KPF:xi + KPF + 1, 1:3].astype(np.float32)
        out[k] = (float(np.median(pt[:, :, 0])) - 128.0,
                  float(np.median(pt[:, :, 1])) - 128.0, c)
    return out


def strip(lab, x0, x1, y0, y1, n=NB, trim=0.12):
    x0 = max(0, int(round(x0))); x1 = min(VW - 1, int(round(x1)))
    y0 = max(0, int(round(y0))); y1 = min(VH - 1, int(round(y1)))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    mx = int(round((x1 - x0) * trim))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, 1:3].astype(np.float32)
    prof = sub.mean(axis=1) - 128.0
    yi = np.linspace(0, prof.shape[0] - 1, n)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, prof.shape[0] - 1)
    fr = (yi - lo)[:, None]
    return (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32)


def unit(v):
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def ang(v1, v2):
    if v1 is None or v2 is None:
        return None
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    c = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def vec_kp(ch, keys):
    """按固定顺序拼 (a,b)，缺失的点整体跳过（返回 (vec, used)）。"""
    v, used = [], []
    for k in keys:
        if k in ch:
            v.extend([ch[k][0], ch[k][1]])
            used.append(k)
    if len(used) < 2:
        return None, 0
    return np.array(v, dtype=np.float32), len(used)


def ang_kp(ch1, ch2, keys):
    vals, w = [], 0.0
    for k in keys:
        if k not in ch1 or k not in ch2:
            continue
        a1, b1, c1 = ch1[k]; a2, b2, c2 = ch2[k]
        n1, n2 = math.hypot(a1, b1), math.hypot(a2, b2)
        if n1 < 8 or n2 < 8:
            continue
        cc = max(-1.0, min(1.0, (a1 * a2 + b1 * b2) / (n1 * n2)))
        vals.append((math.degrees(math.acos(cc)), min(c1, c2)))
        w += min(c1, c2)
    if len(vals) < 2:
        return None
    return sum(v * ww for v, ww in vals) / max(1e-9, w)


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    # ★ 地面单应必须按推理分辨率 640×360 建（measure() 里也是 f*S.W），
    #   取像素才用 1920×1080。两处混用会把地面尺度放大 3 倍。
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    S.MAX_GAP_OCC = 30
    tracks, nid = S.track_rows(d['people']['ylp640'], Hg, -1, -1, verbose=False, gap_plain=8)
    print('追踪：%d 帧，共 %d 个 ID' % (len(tracks), nid))
    by_t = {round(t, 3): {tid: info for tid, info in cur} for t, cur in tracks}

    life, by_id = {}, {}
    for t, cur in tracks:
        for tid, info in cur:
            life[tid] = life.get(tid, 0) + 1
            by_id.setdefault(tid, []).append((round(t, 3), info))
    long_ids = sorted(i for i, v in life.items() if v > 1000)
    print('长轨迹 %d 条: %s' % (len(long_ids), long_ids))

    # ---- 自动找「断轨换号」那一例：一个 ID 在 1.6~1.7 消失，另一个 ID 在 2.3~2.4 出现 ----
    def first_last(tid):
        fs = [t for t, _ in by_id.get(tid, [])]
        return min(fs), max(fs)
    gone, born = None, None
    for tid in by_id:
        f, l = first_last(tid)
        if life.get(tid, 0) < 25:        # 排除一两帧的假检测
            continue
        if 1.55 <= l <= 1.72 and tid not in long_ids:
            gone = (tid, l)
        if 2.28 <= f <= 2.42:
            born = (tid, f)
    print('断轨案例：消失 #%s@%.3f，出现 #%s@%.3f' %
          (gone[0] if gone else '-', gone[1] if gone else 0,
           born[0] if born else '-', born[1] if born else 0))

    # ---- 取帧 ----
    same_pairs, diff_pairs, want = [], [], set()
    rng = np.random.default_rng(7)
    for tid in long_ids:
        fs = [t for t, _ in by_id[tid]]
        for _ in range(150):
            i = int(rng.integers(0, max(1, len(fs) - 1)))
            j = i
            while j < len(fs) and (fs[j] - fs[i]) < 10 / 30.0:
                j += 1
            if j >= len(fs) or (fs[j] - fs[i]) > 40 / 30.0:
                continue
            same_pairs.append((tid, round(fs[i], 3), round(fs[j], 3)))
            want.add(round(fs[i], 3)); want.add(round(fs[j], 3))
    for t, cur in tracks:
        ids = [tid for tid, _ in cur if tid in long_ids]
        if len(ids) >= 2 and rng.random() < 0.03:
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    diff_pairs.append((ids[a], ids[b], round(t, 3)))
                    want.add(round(t, 3))
    for lo, hi in ((1.55, 1.72), (2.28, 2.42)):
        n = int(round(lo * 30))
        while n / 30.0 <= hi + 1e-9:
            want.add(round(n / 30.0, 3)); n += 1
    want = sorted(want)

    store, meta = {}, {}
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = round(n / fps, 3)
        n += 1
        if t > 170.0:
            break
        if t not in set(want):
            continue
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        for tid, info in by_t.get(t, {}).items():
            pp = info['p'] if 'p' in info else info
            b, kp = pp['bbox'], pp['kpts']
            x0, y0, x1, y1 = b[0] * VW, b[1] * VH, b[2] * VW, b[3] * VH
            ch = kp_chroma(lab, kp)
            ys = {k: kp[k][1] * VH for k in range(min(17, len(kp))) if kp[k][2] >= 0.3}
            head = ys.get(0, min(ys.values()) if ys else y0)
            foot = max(ys.values()) if ys else y1
            sh = [ys[k] for k in (5, 6) if k in ys]
            hip = [ys[k] for k in (11, 12) if k in ys]
            rec = {}
            v, nu = vec_kp(ch, KP_T4)
            if v is not None:
                rec['kp_t4'] = unit(v)
            r = ang_kp(ch, ch, KP_T4)     # 只为记录可用点数，无实际意义
            if r is not None:
                rec['_n_t4'] = np.float32(1)
            if sh and hip and max(hip) - min(sh) > 8:
                s = strip(lab, x0, x1, min(sh), max(hip))
                if s is not None:
                    rec['strip_t'] = unit(s)
            s = strip(lab, x0, x1, head, foot)
            if s is not None:
                rec['strip_f'] = unit(s)
            # 肩→脚：避开脸/后脑勺（用户担心的正反面差异只在头那几行）
            if sh:
                s = strip(lab, x0, x1, min(sh), foot)
                if s is not None:
                    rec['strip_sf'] = unit(s)
            # 完全不用骨架，只用框（最省、最抗遮挡误判的版本）
            s = strip(lab, x0, x1, y0, y1)
            if s is not None:
                rec['strip_b'] = unit(s)
            # 逐点夹角法需要原始 (a,b)，单独存
            if ch:
                arr = np.full((17, 3), np.nan, dtype=np.float32)
                for k, (a, bb, c) in ch.items():
                    arr[k] = (a, bb, c)
                rec['kpraw'] = arr.reshape(-1)
            if rec:
                store[(t, tid)] = rec
                meta[(t, tid)] = float(pp.get('score', float('nan')))
    cap.release()
    print('取色 %d 个人帧（解码 %d 帧）' % (len(store), n))

    def get(t, tid, c):
        rec = store.get((round(t, 3), tid))
        if not rec or c not in rec:
            return None
        return rec[c]

    # ---- 通用分布 ----
    METHODS = ('kp_t4', 'strip_t', 'strip_f', 'strip_sf', 'strip_b')
    print('\n%-10s %6s %9s %9s %9s %9s %7s %8s' %
          ('取法', 'n', '同人中位', '同人p90', '异人中位', '异人p10', '分离?', '裕度'))
    dist = {}
    for c in METHODS:
        same, diff = [], []
        for tid, t1, t2 in same_pairs:
            a, b = get(t1, tid, c), get(t2, tid, c)
            r = ang(a, b)
            if r is not None:
                same.append(r)
        for i1, i2, t in diff_pairs:
            a, b = get(t, i1, c), get(t, i2, c)
            r = ang(a, b)
            if r is not None:
                diff.append(r)
        if len(same) < 10 or len(diff) < 10:
            print('%-10s 样本不足 %d/%d' % (c, len(same), len(diff))); continue
        A, B = np.array(same), np.array(diff)
        dist[c] = (A, B)
        m = np.percentile(B, 10) - np.percentile(A, 90)
        print('%-10s %6d %9.1f %9.1f %9.1f %9.1f %7s %+8.1f' %
              (c, len(A), np.median(A), np.percentile(A, 90),
               np.median(B), np.percentile(B, 10), '是' if m > 0 else '重叠', m))

    # 逐点夹角（对照）
    same, diff = [], []
    for tid, t1, t2 in same_pairs:
        r1 = store.get((round(t1, 3), tid), {}).get('kpraw')
        r2 = store.get((round(t2, 3), tid), {}).get('kpraw')
        if r1 is None or r2 is None:
            continue
        ch1 = {k: tuple(r1[k * 3:k * 3 + 3]) for k in range(17) if not np.isnan(r1[k * 3])}
        ch2 = {k: tuple(r2[k * 3:k * 3 + 3]) for k in range(17) if not np.isnan(r2[k * 3])}
        r = ang_kp(ch1, ch2, KP_T4)
        if r is not None:
            same.append(r)
    for i1, i2, t in diff_pairs:
        r1 = store.get((round(t, 3), i1), {}).get('kpraw')
        r2 = store.get((round(t, 3), i2), {}).get('kpraw')
        if r1 is None or r2 is None:
            continue
        ch1 = {k: tuple(r1[k * 3:k * 3 + 3]) for k in range(17) if not np.isnan(r1[k * 3])}
        ch2 = {k: tuple(r2[k * 3:k * 3 + 3]) for k in range(17) if not np.isnan(r2[k * 3])}
        r = ang_kp(ch1, ch2, KP_T4)
        if r is not None:
            diff.append(r)
    if len(same) >= 10 and len(diff) >= 10:
        A, B = np.array(same), np.array(diff)
        m = np.percentile(B, 10) - np.percentile(A, 90)
        print('%-10s %6d %9.1f %9.1f %9.1f %9.1f %7s %+8.1f' %
              ('kp_t4_ang', len(A), np.median(A), np.percentile(A, 90),
               np.median(B), np.percentile(B, 10), '是' if m > 0 else '重叠', m))

    # ---- 阈值命中率：同一个阈值能不能同时"认对人/拒掉别人" ----
    print('\n%-10s %8s %8s %8s' % ('取法', '最优阈值', '同人通过', '异人拒绝'))
    for c, (A, B) in dist.items():
        best = None
        for th in np.arange(10, 61, 1.0):
            tpr = float(np.mean(A <= th)); tnr = float(np.mean(B > th))
            sc = min(tpr, tnr)
            if best is None or sc > best[0]:
                best = (sc, th, tpr, tnr)
        print('%-10s %7.0f° %8.0f%% %8.0f%%' % (c, best[1], 100 * best[2], 100 * best[3]))

    # ---- 关键案例 ----
    if gone and born:
        gi, gt, bi, bt = gone[0], gone[1], born[0], born[1]
        print('\n=== 关键案例：断轨前 #%d 最后几帧 vs 回来时的 #%d ===' % (gi, bi))
        for c in METHODS:
            line = []
            for f in range(5, 0, -1):
                tf = round((int(round(gt * 30)) - f + 1) / 30.0, 3)
                a, b = get(tf, gi, c), get(bt, bi, c)
                r = ang(a, b)
                if r is not None:
                    line.append('%.2f:%.0f°' % (tf, r))
            print('  %-8s %s' % (c, '  '.join(line)))
        # 横向排名：回来那一刻，谁最像他
        print('\n=== 回来那一刻，谁的指纹最像 #%d（越小越像，真值=#%d）===' % (bi, gi))
        # 候选 = 回来那一刻在场的人 + 断轨前在场的人（#gi 在 bt 已不存在，必须从左边窗取）
        cand_ids = set(by_t.get(round(bt, 3), {}))
        for tf, cur in tracks:
            if gt - 0.25 <= tf <= gt:
                cand_ids |= set(tid for tid, _ in cur)
        cand_ids.discard(bi)
        for c in METHODS:
            bvec = get(bt, bi, c)
            rows = []
            for tid in sorted(cand_ids):
                ref, best = None, -2.0
                for tf in [round(x / 30.0, 3) for x in
                           range(int(round((gt - 0.25) * 30)), int(round((bt + 0.2) * 30)) + 1)]:
                    rr = store.get((tf, tid))
                    if not rr or c not in rr:
                        continue
                    sc = meta.get((tf, tid), float('nan'))
                    if sc == sc and sc > best:
                        best, ref = sc, rr[c]
                if ref is None:
                    continue
                r = ang(ref, bvec)
                if r is not None:
                    rows.append((r, tid, best))
            rows.sort()
            print('  %-8s %s' % (c, '  '.join(('#%d %.0f°(分%.2f)' % (i, r, s))
                                              for r, i, s in rows)))


if __name__ == '__main__':
    main()
