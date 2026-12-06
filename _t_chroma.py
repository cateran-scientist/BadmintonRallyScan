"""临时实验（只读视频与 pose_exp_results.json，不改生产代码）：
「骨架点色度向量」能不能判断是不是同一个人。

用户提的方案：取骨架关键点位置的颜色（色度），组成一个向量；
两个人向量的「角度差」越小，越可能是同一个人。

实现：
- 每个关键点取 5x5 patch，转到 CIE-Lab，取 a/b 的中位（Lab 的 a/b 就是色度，
  不含亮度，所以室内光照轻微变化影响小）。
- 关键点置信度 >= 0.3 才用；点落在框外不用。
- 两点相似度 = (a,b) 二维向量的夹角余弦，按置信度加权平均。
- 判据用「角度差」= arccos(cos)，单位度。

评估用「长命轨迹当代理真值」：
- 同一条轨迹内、相隔 10~40 帧的两帧 → 应当是同一人 → 角度差应小
- 同一时刻、两条不同长轨迹 → 应当是不同人 → 角度差应大
- 关键案例：#4 @1.667  vs  #5 @2.333（其实是同一人）
                #4 @1.667  vs  #2/#3 @1.667（确实是不同人）
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2                  # noqa: E402
import rally_stream as rs   # noqa: E402
import _t_gap_story as S    # noqa: E402

KP_MIN_CONF = 0.30
PATCH = 2          # 5x5


def chroma_of_frame(lab, kpts, bbox, W, H):
    """一帧里一个人：返回 {kp_idx: (a, b, conf)}，只用可信且落在框内的点。"""
    x0, y0, x1, y1 = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
    out = {}
    for k in range(min(17, len(kpts))):
        x, y, c = kpts[k][0] * W, kpts[k][1] * H, kpts[k][2]
        if c < KP_MIN_CONF:
            continue
        if not (x0 - 2 <= x <= x1 + 2 and y0 - 2 <= y <= y1 + 2):
            continue
        xi, yi = int(round(x)), int(round(y))
        if xi < PATCH or yi < PATCH or xi >= W - PATCH or yi >= H - PATCH:
            continue
        patch = lab[yi - PATCH:yi + PATCH + 1, xi - PATCH:xi + PATCH + 1]
        a = float(np.median(patch[:, :, 1])) - 128.0
        b = float(np.median(patch[:, :, 2])) - 128.0
        out[k] = (a, b, c)
    return out


def angle_between(p, q, min_norm=6.0):
    """两组 {kp: (a,b,conf)} 的加权平均夹角（度）。范数太小的点跳过（近灰色没方向）。"""
    keys = [k for k in p if k in q]
    if not keys:
        return None, 0
    num = den = 0.0
    wsum = 0.0
    for k in keys:
        a1, b1, c1 = p[k]
        a2, b2, c2 = q[k]
        n1, n2 = math.hypot(a1, b1), math.hypot(a2, b2)
        if n1 < min_norm or n2 < min_norm:
            continue
        cosv = max(-1.0, min(1.0, (a1 * a2 + b1 * b2) / (n1 * n2)))
        w = min(c1, c2)
        num += w * math.degrees(math.acos(cosv))
        wsum += w
    if wsum <= 0:
        return None, 0
    return num / wsum, len(keys)


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), 640, 360)
    rows = d['people']['ylp640']
    S.MAX_GAP_OCC = 30
    tracks, nid = S.track_rows(rows, Hg, -1, -1, verbose=False, gap_plain=8)

    # 每帧：track_id -> (bbox, kpts)
    by_t = {}
    for (t, cur), row in zip(tracks, rows):
        m = {}
        for tid, info in cur:
            p = info['p']
            m[tid] = (p['bbox'], p['kpts'], info['score'])
        by_t[round(t, 3)] = m

    # 只处理需要的帧（长轨迹采样 + 关键案例），避免全片解码
    rng = np.random.default_rng(7)
    life = {}
    for t, cur in tracks:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
    long_ids = [i for i, v in life.items() if v > 1000]
    print('长命轨迹（>1000 帧）：%s' % long_ids)

    # 解码：只解 0~170 s，逐帧读，命中才处理
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print('视频 %dx%d  fps %.3f' % (W, H, fps))

    want = set()
    # 同一轨迹的采样帧对
    same_pairs = []
    by_id_frames = {}
    for t, cur in tracks:
        for tid, _ in cur:
            by_id_frames.setdefault(tid, []).append(t)
    for tid in long_ids:
        fs = by_id_frames[tid]
        for _ in range(120):
            i = rng.integers(0, len(fs) - 1)
            j = i + 1
            # 找间隔 10~40 帧
            while j < len(fs) and (fs[j] - fs[i]) * fps < 10:
                j += 1
            if j >= len(fs):
                continue
            if (fs[j] - fs[i]) * fps > 40:
                continue
            same_pairs.append((tid, round(fs[i], 3), round(fs[j], 3)))
            want.add(round(fs[i], 3))
            want.add(round(fs[j], 3))
    # 不同轨迹的同一时刻采样
    diff_pairs = []
    for t, cur in tracks:
        ts = round(t, 3)
        ids = [tid for tid, _ in cur if tid in long_ids]
        if len(ids) >= 2:
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    if rng.random() < 0.02:
                        diff_pairs.append((ids[a], ids[b], ts))
                        want.add(ts)
    # 关键案例
    for ts in (1.667, 2.333):
        want.add(ts)
    print('需要解码的帧 %d 个（共 %d 帧）' % (len(want), int(170 * fps)))

    chroma = {}   # (t, tid) -> {kp: (a,b,c)}
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1
        if t > 170.0:
            break
        tr = round(t, 3)
        if tr not in want:
            continue
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        for tid, (bbox, kpts, sc) in by_t.get(tr, {}).items():
            c = chroma_of_frame(lab, kpts, bbox, W, H)
            if c:
                chroma[(tr, tid)] = c
    cap.release()
    print('取到色度的人帧 %d' % len(chroma))

    def ang(t1, id1, t2, id2):
        p = chroma.get((round(t1, 3), id1))
        q = chroma.get((round(t2, 3), id2))
        if not p or not q:
            return None
        return angle_between(p, q)

    a_same, a_diff = [], []
    for tid, t1, t2 in same_pairs:
        r = ang(t1, tid, t2, tid)
        if r and r[0] is not None:
            a_same.append(r[0])
    for id1, id2, ts in diff_pairs:
        r = ang(ts, id1, ts, id2)
        if r and r[0] is not None:
            a_diff.append(r[0])

    print('\n=== 角度差分布（度，越小越像同一人）===')
    for name, arr in (('同一人（同一长轨迹，隔 10~40 帧）', a_same),
                      ('不同人（同一时刻两条长轨迹）', a_diff)):
        if not arr:
            print('  %s：无样本' % name)
            continue
        a = np.array(arr)
        print('  %s：n=%d  中位 %.1f  p10 %.1f  p25 %.1f  p75 %.1f  p90 %.1f  p95 %.1f  最大 %.1f'
              % (name, len(a), np.median(a), np.percentile(a, 10), np.percentile(a, 25),
                 np.percentile(a, 75), np.percentile(a, 90), np.percentile(a, 95), a.max()))
    if a_same and a_diff:
        a, b = np.array(a_same), np.array(a_diff)
        print('\n  用 90%% 判据（同一人 p90=%.1f°，不同人 p10=%.1f°）→ 分离%s'
              % (np.percentile(a, 90), np.percentile(b, 10),
                 '开' if np.percentile(a, 90) < np.percentile(b, 10) else '重叠'))

    print('\n=== 关键案例（1.667 / 2.333）===')
    for id1, id2, lbl in ((4, 5, '#4@1.667 vs #5@2.333（同一人）'),
                          (4, 2, '#4@1.667 vs #2@1.667（不同人，图像上遮他的）'),
                          (4, 3, '#4@1.667 vs #3@1.667（不同人，地面最近）'),
                          (4, 1, '#4@1.667 vs #1@1.667（不同人，最近处）')):
        t1 = 1.667 if id1 == 4 else 2.333
        t2 = 2.333 if id2 == 5 else 1.667
        r = ang(t1, id1, t2, id2)
        if r and r[0] is not None:
            print('  %s：角度差 %.1f°（共 %d 个关键点）' % (lbl, r[0], r[1]))
        else:
            print('  %s：样本不足' % lbl)


if __name__ == '__main__':
    main()
