# -*- coding: utf-8 -*-
"""从 TrackNet 球轨迹判定「死球/球落」v3。

步骤
----
1. 连续点连成轨迹（允许 2 帧内断档、单步 <=100px，长度 >=4 才算一条球轨迹，剔除碎片误检）
2. 每条轨迹内：
   a) 若尾部出现 >=0.5s 的「低速 + 贴地」→ 球停在地上：球落 = 低速段起点
   b) 否则若最后一点在低处（y>620）且在下降 → 球落 = 最后可见时刻
      （要求下一条有效轨迹至少 0.6s 后才出现，否则视为被遮挡）
3. 死球段 = 球落 → 下一次有效轨迹出现（或片尾）
"""
import numpy as np

FPS = 30.0


def load_csv(path):
    xs, ys, vs = [], [], []
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            p = line.strip().split(',')
            if len(p) < 4:
                continue
            vs.append(int(p[1]))
            xs.append(float(p[2]))
            ys.append(float(p[3]))
    return np.array(xs), np.array(ys), np.array(vs)


def build_tracks(xs, ys, vs, max_gap=2, max_step=100, min_len=4):
    n = len(vs)
    tracks = []
    cur = []
    for i in range(n):
        if vs[i] != 1:
            continue
        if cur:
            last = cur[-1]
            gap = i - last[0]
            d = ((xs[i] - last[1]) ** 2 + (ys[i] - last[2]) ** 2) ** 0.5
            if gap > max_gap or d > max_step * gap or d > 160:
                if len(cur) >= min_len:
                    tracks.append(cur)
                cur = []
        cur.append((i, float(xs[i]), float(ys[i])))
    if len(cur) >= min_len:
        tracks.append(cur)
    return tracks


def track_landing(tr, win=12):
    """返回 ('rest'|'hide', 球落帧, 说明) 或 None"""
    fr = np.array([p[0] for p in tr], float)
    x = np.array([p[1] for p in tr], float)
    y = np.array([p[2] for p in tr], float)
    n = len(x)
    # 平滑速度：0.4s 窗的位置差（抑制检测抖动）
    k = min(win, n - 1)
    sp = np.zeros(n)
    for i in range(k, n):
        sp[i] = ((x[i] - x[i - k]) ** 2 + (y[i] - y[i - k]) ** 2) ** 0.5 / (k / FPS)
    sp[:k] = sp[k]
    # a) 尾部低速静止
    quiet = (sp < 130) & (y > 620)
    j = n - 1
    if quiet[j]:
        while j > 0 and quiet[j - 1]:
            j -= 1
        dur = (n - 1 - j) / FPS
        if dur >= 0.3:
            # 球落时刻用「静止段之前最后一次明显下落」更贴近触地
            land = j
            lo = max(0, j - int(1.0 * FPS))
            for i in range(j, lo, -1):
                if y[i] - y[i - 1] >= 8 and sp[i] > 180:
                    land = i
                    break
            return 'rest', int(fr[land]), 'quiet %.1fs' % dur
    # b) 结束于低处且明显下坠 -> 落地后被遮挡
    if (n >= 8 and y[-1] > 650 and sp[-1] > 80 and
            y[-min(12, n):].max() - y[-min(12, n):].min() >= 80):
        return 'hide', int(fr[-1]), 'y=%.0f sp=%.0f' % (y[-1], sp[-1])
    return None


def detect(path, t_offset=0.0):
    xs, ys, vs = load_csv(path)
    n = len(vs)
    tracks = build_tracks(xs, ys, vs)
    cand = []
    for ti, tr in enumerate(tracks):
        r = track_landing(tr)
        if r is None:
            continue
        kind, frame, note = r
        t = frame / FPS + t_offset
        if kind == 'hide':
            # 需要下一条有效轨迹 0.6s 后才出现（否则是被遮挡）
            nxt = next((tt[0][0] for tt in tracks[ti + 1:]), None)
            if nxt is not None and (nxt - frame) / FPS < 0.6:
                continue
        cand.append((round(float(t), 2), kind, note, len(tr), frame))
    # 死球段
    dead = []
    for c in cand:
        f = c[4]
        nxt = next((tt[0][0] for tt in tracks if tt[0][0] > f), None)
        dead.append((c[0], round(((nxt if nxt is not None else n) - f) / FPS, 2)))
    return cand, dead, tracks, xs, ys, vs


if __name__ == '__main__':
    import sys
    cands, dead, _, _, _, _ = detect(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
    for c, d in zip(cands, dead):
        print('%7.2f  %-5s  %-16s  dead=%.1fs' % (c[0], c[1], c[2], d[1]))
