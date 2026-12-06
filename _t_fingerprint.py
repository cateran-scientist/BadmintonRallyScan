"""两个问题一起验：
A. 骨骼长度比例能不能当指纹（2D 关键点）——用户的直觉 + 文献里的成熟做法。
B. 指纹改成「这个人的所有帧竖线的平均值」（用户口述），比单帧/高分帧好多少。

数据：annot.mp4 (1920×1080, 30fps) + pose_exp_results.json，170 s，5 个真人，122 个 ID。
真值口径：寿命 >1000 帧的长轨迹，同轨迹跨帧=同一人，同帧两条=不同人。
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

VW, VH = 1920, 1080
NB = 16
CACHE = ROOT / 'sig' / 'fingerprint.npz'

# COCO 17 点的骨骼：(父, 子, 名称)
BONES = [(5, 7, 'L上臂'), (7, 9, 'L前臂'), (6, 8, 'R上臂'), (8, 10, 'R前臂'),
         (5, 11, 'L躯干'), (6, 12, 'R躯干'), (11, 13, 'L大腿'), (13, 15, 'L小腿'),
         (12, 14, 'R大腿'), (14, 16, 'R小腿'), (11, 12, '髋宽'), (5, 6, '肩宽')]


def kp_px(kp):
    return [(kp[k][0] * VW, kp[k][1] * VH, kp[k][2]) for k in range(min(17, len(kp)))]


def bone_ratios(kp, bbox):
    """各骨长 / 身高参照。参照 = 鼻→两踝中点；不可用时用框高。返回 (12,) 与参照来源。"""
    p = kp_px(kp)
    h = max(1.0, (bbox[3] - bbox[1]) * VH)
    ref, src = h, '框高'
    if len(p) > 16 and p[0][2] >= 0.3 and p[15][2] >= 0.3 and p[16][2] >= 0.3:
        mx = (p[15][0] + p[16][0]) / 2
        my = (p[15][1] + p[16][1]) / 2
        d = math.hypot(p[0][0] - mx, p[0][1] - my)
        if d > 30:
            ref, src = d, '鼻→踝'
    out = np.full(len(BONES), np.nan, dtype=np.float32)
    for i, (a, b, _) in enumerate(BONES):
        if a < len(p) and b < len(p) and p[a][2] >= 0.3 and p[b][2] >= 0.3:
            out[i] = math.hypot(p[a][0] - p[b][0], p[a][1] - p[b][1]) / ref
    return out, src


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
    return (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32).reshape(-1)


def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def ang(v1, v2):
    if v1 is None or v2 is None:
        return None
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))))


def rel_l1(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 6:
        return None
    return float(np.mean(np.abs(a[ok] - b[ok]) / np.maximum(1e-6, 0.5 * (a[ok] + b[ok]))))


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)   # 地面用 640×360
    S.MAX_GAP_OCC = 30
    tracks, nid = S.track_rows(d['people']['ylp640'], Hg, -1, -1, verbose=False, gap_plain=8)
    print('追踪 %d 帧 / %d 个 ID' % (len(tracks), nid))
    by_t = {round(t, 3): {tid: info for tid, info in cur} for t, cur in tracks}

    life, by_id = {}, {}
    for t, cur in tracks:
        for tid, info in cur:
            life[tid] = life.get(tid, 0) + 1
            by_id.setdefault(tid, []).append((round(t, 3), info))
    long_ids = sorted(i for i, v in life.items() if v > 1000)
    print('长轨迹 %s' % long_ids)

    # ---------- A. 骨骼比例（不需要视频） ----------
    print('\n===== A. 骨骼长度比例（12 段 / 身高）=====')
    src_cnt = {}
    bones_by_id = {}
    for tid, lst in by_id.items():
        for t, info in lst:
            pp = info['p'] if 'p' in info else info
            v, src = bone_ratios(pp['kpts'], pp['bbox'])
            src_cnt[src] = src_cnt.get(src, 0) + 1
            if np.isfinite(v).sum() >= 8:
                bones_by_id.setdefault(tid, []).append((t, v))
    print('参照来源：%s' % src_cnt)

    # 同一人跨帧：每段骨长比例的离散度
    seg_sd = [[] for _ in BONES]
    for tid in long_ids:
        lst = bones_by_id.get(tid, [])
        if len(lst) < 50:
            continue
        M = np.array([v for _, v in lst])
        for i in range(len(BONES)):
            col = M[:, i][np.isfinite(M[:, i])]
            if len(col) > 50:
                seg_sd[i].append(float(np.std(col) / max(1e-6, np.mean(col))))
    print('每段骨长「同一人内部」的相对标准差（越小越稳）：')
    for i, (a, b, nm) in enumerate(BONES):
        if seg_sd[i]:
            print('  %-6s 中位 %.1f%%' % (nm, 100 * float(np.median(seg_sd[i]))))

    # 逐人平均后，人与人的差异
    proto = {tid: np.nanmedian(np.array([v for _, v in bones_by_id[tid]]), axis=0)
             for tid in long_ids if len(bones_by_id.get(tid, [])) >= 50}
    print('\n各长轨迹的骨长比例中位数（应各自稳定、彼此有差）：')
    hdr = '  %-4s ' % 'ID' + ' '.join('%-5s' % nm for _, _, nm in BONES)
    print(hdr)
    for tid in sorted(proto):
        print('  #%-3d ' % tid + ' '.join('%-5.3f' % x for x in proto[tid]))

    same_d, diff_d, same_a, diff_a = [], [], [], []
    for tid in long_ids:
        lst = bones_by_id.get(tid, [])
        for i in range(0, max(1, len(lst) - 40), 7):
            j = i + 30
            if j >= len(lst):
                break
            r = rel_l1(lst[i][1], lst[j][1])
            if r is not None:
                same_d.append(r)
            aa = ang(lst[i][1], lst[j][1])
            if aa is not None:
                same_a.append(aa)
    ids = sorted(proto)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            r = rel_l1(proto[ids[i]], proto[ids[j]])
            if r is not None:
                diff_d.append(r / 2.0)      # 原型是平均后的，噪声小一半，粗对齐
            aa = ang(proto[ids[i]], proto[ids[j]])
            if aa is not None:
                diff_a.append(aa)
    S1, D1 = np.array(same_d), np.array(diff_d)
    print('\n同一人跨帧：相对 L1 中位 %.3f  p90 %.3f (n=%d)；夹角中位 %.1f° p90 %.1f°'
          % (np.median(S1), np.percentile(S1, 90), len(S1),
             np.median(same_a), np.percentile(same_a, 90)))
    print('不同人      相对 L1 中位 %.3f  p10 %.3f (n=%d)；夹角中位 %.1f° p10 %.1f°'
          % (np.median(D1) if len(D1) else float('nan'),
             np.percentile(D1, 10) if len(D1) else float('nan'), len(D1),
             np.median(diff_a) if diff_a else float('nan'),
             np.percentile(diff_a, 10) if diff_a else float('nan')))
    print('→ 结论看：同人 p90 是否 < 异人 p10。')

    # ---------- B. 竖线：单帧 vs 全帧平均 ----------
    print('\n===== B. 竖线指纹：全帧平均 vs 单帧 =====')
    rng = np.random.default_rng(3)
    want = set()
    for tid in long_ids:
        for t, _ in by_id[tid]:
            want.add(t)
    for lo, hi in ((1.55, 1.72), (2.28, 2.42)):
        n = int(round(lo * 30))
        while n / 30.0 <= hi + 1e-9:
            want.add(round(n / 30.0, 3)); n += 1
    want = set(want)

    strips = {}
    scores = {}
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
        if t not in want:
            continue
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        for tid, info in by_t.get(t, {}).items():
            pp = info['p'] if 'p' in info else info
            b = pp['bbox']
            s = strip(lab, b[0] * VW, b[2] * VW, b[1] * VH, b[3] * VH)
            u = unit(s) if s is not None else None
            if u is not None:
                strips[(t, tid)] = u
                scores[(t, tid)] = float(pp.get('score', float('nan')))
    cap.release()
    print('竖线样本 %d 个人帧' % len(strips))

    # 每人全帧平均
    avg = {}
    for (t, tid), u in strips.items():
        avg.setdefault(tid, []).append(u)
    avg = {tid: unit(np.mean(np.array(v), axis=0)) for tid, v in avg.items()}

    same, diff = [], []
    for tid in long_ids:
        fs = sorted([t for (t, i) in strips if i == tid])
        if len(fs) < 100:
            continue
        half = len(fs) // 2
        a = unit(np.mean([strips[(t, tid)] for t in fs[:half]], axis=0))
        b = unit(np.mean([strips[(t, tid)] for t in fs[half:]], axis=0))
        r = ang(a, b)
        if r is not None:
            same.append(r)
        # 平均 vs 单帧（更贴近真实用法）
        for _ in range(40):
            t = fs[int(rng.integers(0, len(fs)))]
            r2 = ang(avg[tid], strips[(t, tid)])
            if r2 is not None:
                same.append(r2)
    ids = [t for t in long_ids if t in avg]
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            r = ang(avg[ids[i]], avg[ids[j]])
            if r is not None:
                diff.append(r)
    A, B = np.array(same), np.array(diff)
    print('同一人：全帧平均 vs 半段平均 / 平均 vs 单帧')
    print('  中位 %.1f°  p90 %.1f°  (n=%d)' % (np.median(A), np.percentile(A, 90), len(A)))
    print('不同人：全帧平均 vs 全帧平均')
    print('  中位 %.1f°  p10 %.1f°  (n=%d)' % (np.median(B), np.percentile(B, 10), len(B)))
    print('裕度 %+.1f° → %s' % (np.percentile(B, 10) - np.percentile(A, 90),
                              '分离' if np.percentile(B, 10) > np.percentile(A, 90) else '重叠'))

    # 关键案例：#4 断轨前所有帧的平均 vs #5 刚回来那一帧
    print('\n关键案例（用「全帧平均」当参考）：')
    pre = [u for (t, tid), u in strips.items() if tid == 4 and t <= 1.70]
    if pre and (2.333, 5) in strips:
        a4 = unit(np.mean(np.array(pre), axis=0))
        b5 = strips[(2.333, 5)]
        print('  #4 断轨前 %d 帧平均 ↔ #5@2.333 单帧：%.1f°' % (len(pre), ang(a4, b5)))
        rows = []
        for tid in ids:
            if tid == 5:
                continue
            r = ang(avg[tid], b5)
            if r is not None:
                rows.append((r, tid))
        rows.sort()
        print('  同一帧横向：%s' % '  '.join('#%d %.0f°' % (i, r) for r, i in rows))


if __name__ == '__main__':
    main()
