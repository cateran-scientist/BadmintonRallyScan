# -*- coding: utf-8 -*-
"""机标「覆盖账本」与缺口调度

概念
----
覆盖（coverage）：某段时间已经被机标流水线完整扫过 —— 也就是「这段有机标数据」。
缺口（gap）    ：覆盖账本在 [0, 片长] 上的补集 —— 「这段还没有机标数据」。
目标缺口        ：下一步要补的那一段。

对应需求（2026-11-29）
--------------------
「在播放视频时，实时观察当前播放位置后面的 0s~30s 有无完整的机标数据，
  若有缺口，则立即切换到数据缺口开始机标，补完缺口后跳到下一个缺口继续，
  到底循环，直至全视频的所有缺口补齐为止」

挑选规则
--------
1. 观察窗 [播放头, 播放头+30s] 内相交的缺口优先 —— 用户正在看的地方先有机标。
2. 窗口里没有缺口 → 取整片最早的缺口（把剩下的补完）。
3. 一个缺口内部再按播放头切成两段，**先扫播放头那一侧**：
   这样「刚打开视频就播放」时结果还是从播放头右边开始出（和旧行为一致），
   而不是从整片最开头开始、让用户干等。
"""

MERGE_EPS = 0.05      # 区间合并容差（秒）
MIN_GAP = 0.5         # 小于这个长度的缺口不算缺口（解码抖动）
WINDOW = 30.0         # 播放头后面的观察窗（秒）


# ---------------- 区间集合运算 ----------------
def merge(intervals):
    """把区间列表合并成有序不重叠的 [(a, b), ...]。"""
    xs = []
    for it in intervals or []:
        try:
            a, b = float(it[0]), float(it[1])
        except (TypeError, ValueError, IndexError):
            continue
        if b - a > MERGE_EPS:
            xs.append((a, b))
    if not xs:
        return []
    xs.sort()
    out = [list(xs[0])]
    for a, b in xs[1:]:
        if a <= out[-1][1] + MERGE_EPS:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return [(round(a, 2), round(b, 2)) for a, b in out]


def subtract(intervals, a, b):
    """从区间列表里挖掉 [a, b]，返回剩下的区间。"""
    out = []
    for x, y in intervals:
        if b <= x or a >= y:
            out.append((x, y))
            continue
        if x < a:
            out.append((x, a))
        if y > b:
            out.append((b, y))
    return out


def gaps(intervals, duration):
    """覆盖账本在 [0, duration] 上的补集 = 缺口列表。"""
    try:
        dur = float(duration)
    except (TypeError, ValueError):
        return []
    if dur <= 0:
        return []
    left = [(0.0, dur)]
    for a, b in merge(intervals):
        left = subtract(left, a, b)
    return [(round(a, 2), round(b, 2)) for a, b in left if b - a >= MIN_GAP]


def covered_ratio(intervals, duration):
    """覆盖率 0~1（已有机标数据的时间占比）。"""
    try:
        dur = float(duration)
    except (TypeError, ValueError):
        return 0.0
    if dur <= 0:
        return 0.0
    tot = sum(b - a for a, b in merge(intervals))
    return max(0.0, min(1.0, tot / dur))


def window_gap(gap_list, playhead, window=WINDOW):
    """观察窗 [playhead, playhead+window] 里相交的缺口（没有则 None）。"""
    if playhead is None:
        return None
    try:
        p = float(playhead)
    except (TypeError, ValueError):
        return None
    w0, w1 = p, p + float(window)
    for a, b in gap_list or []:
        if b > w0 + 0.05 and a < w1 - 0.05:
            return (a, b)
    return None


def uncovered(intervals, window):
    """window 这段里还没被 intervals 覆盖的部分（按时间排好）。"""
    try:
        w0, w1 = float(window[0]), float(window[1])
    except (TypeError, ValueError, IndexError):
        return []
    if w1 - w0 <= MIN_GAP:
        return []
    left = [(w0, w1)]
    for a, b in merge(intervals):
        left = subtract(left, a, b)
    return [(round(a, 2), round(b, 2)) for a, b in left if b - a >= MIN_GAP]


def order_gaps(gap_list, playhead=None):
    """缺口排序：播放头**之后**的先补（由近到远），播放头之前的最后补。

    这样「刚打开就播放」时机标还是从播放头右边开始往后走，跟旧的两遍扫描
    （先扫到片尾、再回片头）观感一致；播放头之前的那一大段放到最后补。

    注意：这是「没有作业在跑、要挑下一个缺口」时用的顺序。
    作业已经在跑的时候**不要**用它去改目标 —— 那会造成来回跳（见 need_switch）。
    """
    gs = sorted(gap_list or [])
    if playhead is None:
        return gs
    try:
        p = float(playhead)
    except (TypeError, ValueError):
        return gs
    after = [g for g in gs if g[0] >= p - 0.05]
    before = [g for g in gs if g[0] < p - 0.05]
    return after + before


def window_hole(gap, w0, w1):
    """缺口 gap 落在观察窗 [w0, w1] 里的那一段（没有则 None）。

    注意必须拿「缺口」来算，而不是拿「窗口里没被覆盖的部分」来算：
    后者会把「窗口里已被覆盖、但覆盖区间边界正好切在窗口中间」的情况
    误报成一个洞，让调度器以为那里还缺数据。
    """
    try:
        a = max(float(gap[0]), float(w0))
        b = min(float(gap[1]), float(w1))
    except (TypeError, ValueError, IndexError):
        return None
    return (a, b) if b - a > MIN_GAP else None


def pick_target(gap_list, playhead=None, window=WINDOW):
    """挑下一个要补的缺口：窗口内的优先，否则按播放头排序后的第一个。"""
    gs = list(gap_list or [])
    if not gs:
        return None
    g = window_gap(gs, playhead, window)
    if g:
        return g
    return order_gaps(gs, playhead)[0]


def split_for_playhead(gap, playhead, margin=0.0, duration=None):
    """把一个缺口按播放头切成有序的扫描段。

    播放头落在缺口中间时：先扫 [播放头, 缺口尾]，再扫 [缺口头, 播放头]。
    这样刚打开视频就播放时，机标结果还是从播放头右边开始出。

    margin：每段向两侧多扫一点（秒），避免跨边界的回合被切成两半。
    """
    try:
        g0, g1 = float(gap[0]), float(gap[1])
    except (TypeError, ValueError, IndexError):
        return []
    if g1 - g0 <= MIN_GAP:
        return []
    try:
        p = float(playhead)
    except (TypeError, ValueError):
        p = g0
    anchor = max(g0, min(p, g1))

    segs = []
    if anchor < g1 - MIN_GAP:
        segs.append((anchor, g1))
    if anchor - g0 > MIN_GAP:
        segs.append((g0, anchor))
    if not segs:
        segs = [(g0, g1)]

    m = float(margin or 0.0)
    out = []
    for a, b in segs:
        a -= m
        b += m
        if duration:
            a = max(0.0, a)
            b = min(float(duration), b)
        if b - a > MIN_GAP:
            out.append((round(a, 2), round(b, 2)))
    # 加了余量之后可能出现「后一段完全被前一段包住」的情况（缺口很短时），
    # 去掉重复的那段，别白扫一遍。
    keep = []
    for i, (a, b) in enumerate(out):
        if any(out[j][0] <= a + 0.05 and out[j][1] >= b - 0.05 for j in range(i)):
            continue
        keep.append((a, b))
    return keep


def segments_cover(segments, gap, tol=0.05):
    """给定一组扫描段，是否覆盖了缺口 gap 的一部分（有交集即可）。"""
    try:
        ga, gb = float(gap[0]), float(gap[1])
    except (TypeError, ValueError, IndexError):
        return False
    for s in segments or []:
        try:
            a, b = float(s[0]), float(s[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (gb <= a + tol or ga >= b - tol):
            return True
    return False
