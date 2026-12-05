# -*- coding: utf-8 -*-
"""从 TrackNet 球轨迹判定「死球/球落」v2。

死球判据（画面）：
  A) 球有 0.2s 以上不可见，且最后可见位置在低处（y>550）或正在下降；
  B) 球可见但速度 < 45px/s 且 y>600，持续 >=0.3s（球在地上不动/被拿着走）。
死球状态持续 >=0.8s 才记为一次球落，球落时刻 = 进入死球的时刻。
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


def supported(xs, ys, vs, span=2, rad=90):
    """保留有邻近可见点支撑的检测（去掉孤立误检）"""
    n = len(vs)
    keep = np.zeros(n, bool)
    vis = vs == 1
    for i in range(n):
        if not vis[i]:
            continue
        cnt = 0
        for j in range(max(0, i - span), min(n, i + span + 1)):
            if j != i and vis[j] and ((xs[j] - xs[i]) ** 2 + (ys[j] - ys[i]) ** 2) ** 0.5 < rad:
                cnt += 1
        keep[i] = cnt >= 1
    return keep


def detect(path, t_offset=0.0):
    xs, ys, vs = load_csv(path)
    n = len(vs)
    keep = supported(xs, ys, vs)
    t = np.arange(n) / FPS + t_offset
    dead = np.zeros(n, bool)
    kind = [''] * n
    # A) 不可见超过 0.2s
    run = 0
    for i in range(n):
        if keep[i]:
            run = 0
        else:
            run += 1
        if run >= int(0.2 * FPS):
            # 回溯最后可见点
            j = i
            while j >= 0 and not keep[j]:
                j -= 1
            if j >= 0 and (ys[j] > 550 or (j >= 3 and ys[j] > ys[max(0, j - 3)] + 3)):
                dead[i] = True
                kind[i] = 'hide'
    # B) 可见但低速贴地
    sp = np.zeros(n)
    for i in range(n):
        if keep[i] and i > 0 and keep[i - 1]:
            sp[i] = ((xs[i] - xs[i - 1]) ** 2 + (ys[i] - ys[i - 1]) ** 2) ** 0.5 * FPS
        else:
            sp[i] = np.nan
    quiet_run = 0
    for i in range(n):
        if keep[i] and not np.isnan(sp[i]) and sp[i] < 45 and ys[i] > 600:
            quiet_run += 1
        else:
            quiet_run = 0
        if quiet_run >= int(0.3 * FPS):
            dead[i] = True
            kind[i] = 'rest'
    # 死球段 >=0.8s 才算球落
    events = []
    i = 0
    while i < n:
        if dead[i]:
            j = i
            while j + 1 < n and (dead[j + 1] or not keep[j + 1]):
                j += 1
            if (j - i) / FPS >= 0.8:
                events.append((round(float(t[i]), 2), kind[i], round((j - i) / FPS, 2)))
            i = j + 1
        else:
            i += 1
    return events, t, dead


if __name__ == '__main__':
    import sys
    evs, _, _ = detect(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0)
    for e in evs:
        print('%7.2f  %-5s  dur=%.1fs' % e)
