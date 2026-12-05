# -*- coding: utf-8 -*-
"""机标回合重建：发球画 + 死球画 + 击球声（后端版）

2026-12-04 从 index.html 搬到后端，前端只负责显示。
规则与前端 js 版一一对应：

1. 击球声按 GAP=5.0 s 断链（人标 37 个回合：回合内相邻击球间隔 p95=2.53 s、
   p99=3.69 s、最大 4.64 s；回合之间的最小间隔 8.17 s。5.0 s 既不切真回合，
   也不会跨回合乱连）。允许 1 拍的回合。
2. 起点吸附到段首 ±3 s 内最近的真实发球标记；没有发球的段丢弃
   （邻场击球声连出来的假回合没有发球）。
3. 终点 = 最后一拍 + 0.9 s；终点后超过 2 s 没击球声就剪掉。
4. 死球画只用于切长链：安静段之后 3.5 s 内 ≥2 拍且活动 ≥0.03 视为短暂停顿。
5. 发球补漏：有发球没回合时，附近有击球链用链尾定终点，否则最多补 1.5 s。
"""

import math

GAP = 5.0            # 击球声断链间隔（秒），按人标间隔分布标定
MIN_HITS = 1         # 允许 1 拍的回合
PRE = 0.25           # 起点 = 首拍 - 0.25
POST = 0.9           # 终点 = 末拍 + 0.9
PLAN_VERSION = 3     # 算法版本：写进缓存标记，改算法后重启会自动重算
MIN_ACT = 0.015
SNAP_BACK = 3.0
SNAP_FWD = 1.5
CONT_WIN = 3.5
CONT_HITS = 2
CONT_ACT = 0.03
FILL_ACT = 0.03
FILL_START = 2.5
FILL_CAP = 1.5
FILL_GAP = 3.1        # 补漏时链尾只按紧凑间隔延伸，避免把邻场击球声拖进来
MERGE_GAP = 0.5

# 死球画参数（见 index.html computeGroundDead 的标定说明）
DEAD_LOW = 0.02
DEAD_ACT = 0.03
DEAD_GRACE = 1.2
DEAD_BEFORE = 5.0
DEAD_GAP = 9.0


def _resample10(hist):
    """把任意帧率的 [t, v] 重采样成 10 Hz（同格取均值），返回 T, PS。"""
    T, V = [], []
    bb = None
    ts = ss = 0.0
    c = 0
    for p in (hist or []):
        try:
            t = float(p[0])
            v = float(p[1])
        except Exception:
            continue
        if not (math.isfinite(t) and math.isfinite(v)):
            continue
        b = int(math.floor(t / 0.1 + 1e-5))
        if bb is not None and b != bb:
            T.append(ts / c)
            V.append(ss / c)
            ts = ss = 0.0
            c = 0
        bb = b
        ts += t
        ss += v
        c += 1
    if c:
        T.append(ts / c)
        V.append(ss / c)
    PS = [0.0]
    for v in V:
        PS.append(PS[-1] + v)
    return T, PS


def _lb(arr, t):
    lo, hi = 0, len(arr)
    while lo < hi:
        m = (lo + hi) >> 1
        if arr[m] < t:
            lo = m + 1
        else:
            hi = m
    return lo


def _mean(T, PS, a, b):
    i = _lb(T, a)
    j = _lb(T, b + 1e-9)
    return (PS[j] - PS[i]) / (j - i) if j > i else 0.0


def _peak(T, PS, a, b):
    """窗口内的活动峰值（用峰值而不是均值判断「前面有没有活动」：
    短回合结束时活动还没完全升起来，均值会被压到 0.03 以下而漏掉死球）。"""
    i = _lb(T, a)
    j = _lb(T, b + 1e-9)
    pk = 0.0
    for k in range(i, j):
        v = PS[k + 1] - PS[k]
        if v > pk:
            pk = v
    return pk


def _merge_lulls(ds, marks, hits, win=4.0):
    """两个死球之间没有发球画时，检查前一个死球后 4 秒内是否又出现击球声。

    出现，说明这一分还在继续，前一个只是回合中段的短暂停顿，删掉它、
    以后一个为准；没出现，说明是两段独立的安静（中途可能漏了发球画），都保留。
    在 annot 上：45 条 → 41 条，删掉 1:43.8、6:03.8 两条回合中段的误报，
    可信度 95.6% → 100%，检测率保持 100%。
    """
    if not ds:
        return ds
    keep = [ds[0]]
    for d in ds[1:]:
        no_serve = not any(keep[-1] - 0.01 < m < d for m in marks)
        if no_serve and any(keep[-1] < h <= keep[-1] + win for h in hits):
            keep[-1] = d
        else:
            keep.append(d)
    return keep


def deads(hist, marks=None, hits=None):
    """死球时刻：地面活动安静满 1.2 s，且再往前 5 s 出现过活动（看峰值）。

    2026-12-04 对比：用「前 5 s 均值」时 39 条（可信度 94.9%、检测率 97.7%），
    改用「前 5 s 峰值」后 45 条（可信度 95.6%、检测率 100%），
    多出的 3 条都落在回合结束后的间隔里，误报仍只有 1:43.8、6:03.8 两条。
    再对「两个死球之间没有发球画」的连续对做一次去重（见 _merge_lulls），
    得到 41 条、可信度 100%、检测率 100%。
    """
    T, PS = _resample10(hist)
    out = []
    if len(T) < 20:
        return out
    armed = True
    last = -9.0
    for t in T:
        if not armed:
            if _mean(T, PS, t - 0.5, t) > DEAD_ACT:
                armed = True
            continue
        if t - last < DEAD_GAP:
            continue
        q = _mean(T, PS, t - DEAD_GRACE, t)
        before = _peak(T, PS, t - DEAD_GRACE - DEAD_BEFORE, t - DEAD_GRACE)
        if q < DEAD_LOW and before > DEAD_ACT:
            out.append(t)
            last = t
            armed = False
    if marks is not None and hits is not None:
        out = _merge_lulls(out, sorted(float(m) for m in marks),
                           sorted(float(h[0]) for h in hits if len(h) >= 2))
    return out


def serves(hist):
    """发球（疑似）标记：帧差「安静 → 抬升」+「急停再起」。返回 [[t, s, cur], ...]。"""
    out = []
    if not hist or len(hist) < 20:
        return out
    # 统一重采样成 0.1 s（与前端一致）
    R = []
    bb = None
    tsum = ssum = 0.0
    cnt = 0
    for p in hist:
        try:
            t = float(p[0])
            v = float(p[1])
        except Exception:
            continue
        if not (math.isfinite(t) and math.isfinite(v)):
            continue
        b = int(math.floor(t / 0.1 + 1e-5))
        if bb is not None and b != bb:
            R.append([tsum / cnt, ssum / cnt])
            tsum = ssum = 0.0
            cnt = 0
        bb = b
        tsum += t
        ssum += v
        cnt += 1
    if cnt:
        R.append([tsum / cnt, ssum / cnt])
    hist = R
    dts = []
    for k in range(1, min(len(hist), 31)):
        d = hist[k][0] - hist[k - 1][0]
        if d > 0.002:
            dts.append(d)
    dts.sort()
    hz = 1.0 / max(0.005, dts[len(dts) >> 1] if dts else 0.1)
    sidx = lambda sec: int(round(sec * hz))
    if len(hist) < sidx(1.2) + 2:
        return out

    def gap_at(k):
        return hist[k + 1][0] - hist[k][0] > 0.25

    def win_mean(n, sa, sb):
        a, b = sidx(sa), sidx(sb)
        s = 0.0
        c = 0
        for k in range(n - b, n - a + 1):
            if k < 0 or k >= len(hist):
                return None
            if k + 1 < len(hist) and gap_at(k):
                return None
            s += hist[k][1]
            c += 1
        return s / c if c else None

    main = []
    for n in range(sidx(1.2), len(hist)):
        t, s = hist[n][0], hist[n][1]
        pre = win_mean(n, 0.1, 0.7)
        cur = win_mean(n, 0.0, 0.2)
        quiet = win_mean(n, 0.0, 1.1)
        if pre is None or cur is None or quiet is None:
            continue
        if cur > max(0.016, 2.8 * pre) and quiet < 0.010:
            main.append([t, s, cur])
    main.sort(key=lambda x: -x[2])
    for c in main:
        if not any(abs(e[0] - c[0]) < 2.0 for e in out):
            out.append(c)
    out.sort(key=lambda x: x[0])
    third = []
    back = sidx(1.5)
    min_cnt = max(5, sidx(0.5))
    for k in range(1, len(hist)):
        s = hist[k][1]
        if not (s < 0.001):
            continue
        pk = 0.0
        ok = True
        for j in range(k - 1, max(-1, k - back - 1), -1):
            if gap_at(j):
                ok = False
                break
            if hist[j][1] > pk:
                pk = hist[j][1]
        if not ok or pk <= 0.015:
            continue
        pf = 0.0
        okf = True
        cnt = 0
        for j in range(k + 1, min(len(hist), k + back + 1)):
            if gap_at(j - 1):
                okf = False
                break
            if hist[j][1] > pf:
                pf = hist[j][1]
            cnt += 1
        if not okf or cnt < min_cnt or pf <= 0.02:
            continue
        third.append([hist[k][0], s, 3])
    res = out
    if third:
        res = list(out)
        for d in third:
            if not any(abs(d[0] - e[0]) <= 2.0 for e in res):
                res.append(d)
        res.sort(key=lambda x: x[0])
    return [[max(0.0, d[0] - 0.2), d[1], d[2]] for d in res]


def segment(hits, gap=GAP, min_hits=MIN_HITS):
    """击球声断链 → 原始回合 [{'start': 首拍-PRE, 'end': 末拍+POST}]。"""
    hs = sorted([[float(h[0]), float(h[1])] for h in (hits or [])
                 if len(h) >= 2 and math.isfinite(float(h[0]))], key=lambda x: x[0])
    chains, cur = [], []
    for h in hs:
        if cur and h[0] - cur[-1][0] > gap:
            chains.append(cur)
            cur = []
        cur.append(h)
    if cur:
        chains.append(cur)
    out = []
    for c in chains:
        if len(c) < min_hits:
            continue
        st = max(0.0, c[0][0] - PRE)
        en = c[-1][0] + POST
        if en - st >= 0.4:
            out.append({'start': round(st, 3), 'end': round(en, 3)})
    return out


def plan(raw, marks, dead_times, hist, hits):
    """按发球画/死球画/击球声重建机标回合。"""
    T, PS = _resample10(hist)
    A = (T, PS)
    act = lambda a, b: _mean(T, PS, a, b)
    H = sorted([[float(h[0]), float(h[1])] for h in (hits or [])
                if len(h) >= 2 and math.isfinite(float(h[0]))], key=lambda x: x[0])
    marks = sorted(float(m) for m in (marks or []))
    dead_times = sorted(float(d) for d in (dead_times or []))

    def near(t, a, b):
        best, bd = None, 1e18
        for m in marks:
            if m < a:
                continue
            if m > b:
                break
            d = abs(m - t)
            if d < bd:
                bd, best = d, m
        return best

    def last_hit(a, b):
        t = None
        for h in H:
            if h[0] < a:
                continue
            if h[0] > b:
                break
            t = h[0]
        return t

    def hits_between(a, b):
        n = 0
        for h in H:
            if h[0] < a:
                continue
            if h[0] > b:
                break
            n += 1
        return n

    out = []
    # 1) 原始回合按死球切段
    for r in raw:
        st0, en0 = float(r['start']), float(r['end'])
        cut = [st0]
        for d in dead_times:
            if st0 + 0.3 < d < en0 - 0.3:
                cut.append(d)
        cut.append(en0)
        cur = None
        for i in range(len(cut) - 1):
            a, b = cut[i], cut[i + 1]
            if b - a < 0.4:
                continue
            if i > 0 and cur is not None:
                if (hits_between(a + 0.2, a + CONT_WIN) >= CONT_HITS
                        and act(a, a + 3.0) >= CONT_ACT):
                    lh = last_hit(a - 0.5, b + 0.5)
                    cur['end'] = max(cur['end'], min(b + 0.5, (lh if lh is not None else b - POST) + POST))
                    continue
                cur = None
            if act(a, b) < MIN_ACT:
                continue
            st = near(a, a - SNAP_BACK, a + SNAP_FWD)
            if st is None:
                continue
            cur = {'start': st, 'end': max(st, b)}
            out.append(cur)
    # 2) 发球补漏
    for m in marks:
        if any(r['start'] - 2.0 <= m <= r['end'] + 0.5 for r in out):
            continue
        if act(m, m + 3.0) < FILL_ACT:
            continue
        idx, bd = -1, 1e18
        for i, h in enumerate(H):
            t = h[0]
            if t < m - 1.0 or t > m + FILL_START:
                continue
            d = abs(t - m)
            if d < bd:
                bd, idx = d, i
        if idx >= 0:
            j = idx
            while j + 1 < len(H) and H[j + 1][0] - H[j][0] <= FILL_GAP:
                j += 1
            end = H[j][0] + POST
        else:
            end = None
            t = m + 0.8
            while t <= m + FILL_CAP + 1e-9:
                if act(t - 0.8, t) < 0.02 and act(t - 2.8, t - 0.8) > 0.025:
                    end = t
                    break
                t = round(t + 0.1, 3)
            if end is None:
                end = m + FILL_CAP
        if end - m >= 0.4:
            out.append({'start': m, 'end': end})
    # 3) 尾巴修剪
    for r in out:
        lh = last_hit(r['start'] - 1.0, r['end'])
        if lh is not None and r['end'] - lh > 2.0 and lh + POST >= r['start'] + 0.4:
            r['end'] = lh + POST
    # 4) 合并
    out.sort(key=lambda x: x['start'])
    merged = []
    for r in out:
        if merged and r['start'] <= merged[-1]['end'] + MERGE_GAP:
            merged[-1]['end'] = max(merged[-1]['end'], r['end'])
        else:
            merged.append({'start': r['start'], 'end': r['end']})
    for r in merged:
        r['start'] = round(r['start'], 2)
        r['end'] = round(r['end'], 2)
        r['duration'] = round(r['end'] - r['start'], 2)
        r['score'] = r['duration']
    return merged


def build(hits, ground_hist):
    """从击球声 + 地面活动直接生成最终机标回合（后端入口）。"""
    if not hits or not ground_hist:
        return []
    raw = segment(hits)
    if not raw:
        return []
    mk = [e[0] for e in serves(ground_hist)]
    dd = deads(ground_hist, mk, hits)
    return plan(raw, mk, dd, ground_hist, hits)
