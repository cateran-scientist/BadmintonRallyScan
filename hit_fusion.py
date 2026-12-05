# -*- coding: utf-8 -*-
"""声音 + 画面融合击球（服务端口径）。

与 index.html 里的 HIT_CAL 完全一致（同一组标定/融合常数），
实验与拟合过程见 _combo_final.py。

用途：机标球落原来用「纯音频机标击球」当锚点，会把音频击球的误报/漏报
直接传染给球落。这里先算出「机标击球」（声音信心 + 画面信心 → 融合信心），
只把达到阈值的事件交给 audio48.detect_landings 当锚点。
"""
import bisect
import hashlib
import json
import math
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
SIGNAL_DIR = os.path.join(ROOT, 'sig')

PAIR_GAP = 0.35       # 声音/画面视为同一次击球的时间差上限
DEDUP_GAP = 0.35      # 同一路这么近的两个峰视为重复

# 参数来源：annot.mp4 0-170 s 人标所有击球（hits，48 个）上拟合
CAL_AUDIO = {'mu': [27.0179, 3.1630], 'sd': [10.1071, 1.8920],
             'w': [0.9190, 0.3530], 'b': 2.5430}
CAL_VIDEO = {'mu': [0.6292, 0.1979, 3.2400], 'sd': [0.2068, 0.1260, 1.6440],
             'w': [0.0560, 0.7270, 0.4790], 'b': 0.8270}
CAL_FUSE = {'mu': [1.6078, 0.6324, 0.6082, 0.7353],
            'sd': [1.4024, 0.4822, 0.9649, 0.4412],
            'w': [1.3923, 0.9341, 0.7043, 0.5267], 'b': 1.3688}
THR = 0.559           # 0-170 s 上「命中最多、误报最少（TP-FP 最大）」求出的阈值


def key_of(path):
    return os.path.normcase(os.path.abspath(path))


def vhit_file(path):
    key = hashlib.sha1(key_of(path).encode()).hexdigest()[:16]
    return os.path.join(SIGNAL_DIR, 'vhit_%s.json' % key)


def load_vhit(path):
    """读 scene_hit.py 的画面缓存；没有就返回空（融合退化成纯音频）。"""
    if not path:
        return {'score': [], 'events': []}
    try:
        with open(vhit_file(path), encoding='utf-8') as f:
            j = json.load(f)
        if int(j.get('schema') or 0) != 1:
            return {'score': [], 'events': []}
        return {'score': j.get('score') or [], 'events': j.get('events') or []}
    except Exception:
        return {'score': [], 'events': []}


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z))


def _logistic(x, par):
    z = par['b']
    for i, v in enumerate(x):
        z += par['w'][i] * (v - par['mu'][i]) / (par['sd'][i] or 1.0)
    return _sigmoid(z)


def _logit(p):
    p = min(1 - 1e-6, max(1e-6, p))
    return math.log(p / (1 - p))


def _density(times, t):
    """3 秒内、0.35 秒外的同类事件数（times 已排序，二分计数）。

    回合判断里每 0.9 秒就要重算一次融合，这里不能是 O(N²)。
    """
    return (bisect.bisect_right(times, t + 3.0) - bisect.bisect_right(times, t + 0.35)
            + bisect.bisect_left(times, t - 0.35) - bisect.bisect_left(times, t - 3.0))


def _nms(pairs):
    """同一路 0.35 秒内去重，留原始分数高的。"""
    out = []
    for t, s in sorted((float(t), float(s)) for t, s in pairs):
        if out and t - out[-1][0] < DEDUP_GAP:
            if s > out[-1][1]:
                out[-1] = (t, s)
        else:
            out.append((t, s))
    return out


def audio_conf(events):
    """events: [(t, 强度)] → [(t, 声音信心)]。"""
    ev = _nms(events)
    ts = [t for t, _ in ev]
    return [(t, _logistic([s, _density(ts, t)], CAL_AUDIO)) for t, s in ev]


def video_conf(events, score_curve):
    """events: [[t, 峰分, ...]] → [(t, 画面信心)]。

    实时机标里每 0.9 秒要重算一次，曲线可能上万点：用二分把 ±2 s 窗口
    缩出来，别对整个曲线做全扫描。
    """
    ev = _nms((float(e[0]), float(e[1])) for e in events if len(e) >= 2)
    ts = [t for t, _ in ev]
    curve = sorted((float(t), float(v)) for t, v in score_curve)
    ct = [t for t, _ in curve]
    out = []
    for t, v in ev:
        j0 = bisect.bisect_left(ct, t - 2.0)
        j1 = bisect.bisect_right(ct, t + 2.0)
        n = j1 - j0
        hi = 0
        for u, s in curve[j0:j1]:
            if s >= v * 0.8:
                hi += 1
        above = hi / n if n else 0.0
        out.append((t, _logistic([v, above, _density(ts, t)], CAL_VIDEO)))
    return out


def fuse_confs(a_conf, v_conf, thr=THR):
    """两路 0.35 s 内配对，逻辑回归融合；只返回 ≥ 阈值的 [(t, 总信心)]。"""
    a = sorted(a_conf)
    v = sorted(v_conf)
    vt = [t for t, _ in v]
    pairs = []
    for i, (ta, _) in enumerate(a):
        # 用浮点比较 d <= PAIR_GAP 与旧实现保持一致（边界上 0.35 的舍入很敏感）；
        # 二分只负责把候选范围缩小到 ±PAIR_GAP 附近。
        j0 = bisect.bisect_left(vt, ta - PAIR_GAP - 1e-9)
        j1 = bisect.bisect_right(vt, ta + PAIR_GAP + 1e-9)
        for j in range(j0, j1):
            d = abs(ta - vt[j])
            if d <= PAIR_GAP:
                pairs.append((d, i, j))
    pairs.sort()
    ua, uv = set(), set()
    cl = []
    for _, i, j in pairs:
        if i in ua or j in uv:
            continue
        ua.add(i)
        uv.add(j)
        cl.append((a[i][0], a[i][1], v[j][1]))
    for i, (t, p) in enumerate(a):
        if i not in ua:
            cl.append((t, p, None))
    for j, (t, p) in enumerate(v):
        if j not in uv:
            cl.append((t, None, p))
    out = []
    for t, pa, pv in cl:
        x = [_logit(pa) if pa is not None else 0.0, 1.0 if pa is not None else 0.0,
             _logit(pv) if pv is not None else 0.0, 1.0 if pv is not None else 0.0]
        p = _logistic(x, CAL_FUSE)
        if p >= thr:
            out.append((t, p))
    out.sort()
    return out


def fused_events(audio_events, vhit_events, score_curve, thr=THR):
    """便利函数：一次算完（测试/离线用）。"""
    return fuse_confs(audio_conf(audio_events),
                      video_conf(vhit_events, score_curve), thr)
