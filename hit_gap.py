# -*- coding: utf-8 -*-
"""击球间隔先验（hazard）+ 序列解码

核心事实（91 人标击球 / 38 回合，脚本 _task_gap.py）
--------------------------------------------------
* 回合内间隔 74 个：0.54 - 1.78s，中位 0.90s，p95 1.48s
* 回合间间隔 12 个：3.25 - 34.52s，中位 7.64s
* 1.8 - 3.2s 之间：0 个样本（人标的盲区）

「间隔越大，中间越可能发生了上回合结束 + 下回合开始」——这条是对的，而且
可以量化成一个连续的 hazard，而不是一个台阶。但有个必须一起建模的东西：

    机器看到的间隔 ≠ 真实间隔。漏掉中间那一拍，间隔就被"膨胀"了。

所以这里用生成模型：
    真实回合内间隔        Gamma(alpha=11.7, theta=0.084)      （均值 0.98s）
    中间漏 k 拍          k ~ 几何分布，P(k) = (1-r)^k · r
    观察到的间隔          Gamma((k+1)·alpha, theta)           ← 卷积后还是 Gamma
    回合间间隔            对数正态（中位 7.6s，sigma 0.75）
    后验                 P(break|Δ) = π·f_be / (π·f_be + (1-π)·f_in_r)

结果（π=0.15）：

    r=0.51（现在）   P(2.2)=0.04  P(3.0)=0.10  P=0.5 在 6.0s
    r=0.80（音频修好后）P(2.2)=0.07  P(3.0)=0.28  P=0.5 在 3.6s
    r=0.95（目标）   P(2.2)=0.20  P(3.0)=0.74  P=0.5 在 2.7s

**同一个公式，检测率越高，自动切得越紧**——不需要为每个版本手调 GAP。
另外，回合误合并（两个回合被连成一段）比误切贵得多（合并 = 两个回合全丢），
所以实际决策阈值 τ 取 0.5 以下：cut_point() 给出等价断点。

用法
----
    import hit_gap
    segs = hit_gap.decode(times, scores=None, detect_rate=0.51, tau=0.35)
    p    = hit_gap.break_prob(dt, detect_rate=0.51)
    hit_gap.suppress_double(times, scores)      # <0.45s 双击抑制
    print(hit_gap.cut_point(detect_rate=0.51, tau=0.35))
"""
import numpy as np

# ---- 间隔参数（秒）----
T_DOUBLE = 0.30   # 比这更近的两拍视为同一拍（双击/混响）。注意这是「声音时间轴」：
                  # 人标按键比声音晚 ~0.25s，人标最小间隔 0.54s 对应声音轴 ~0.29s；
                  # 实测相邻真拍声音间隔 p10=0.49s、p5=0.20s → 旧值 0.45 会吃掉真拍
T_FAST = 0.60     # 期望窗口下沿
T_MODE = 0.90     # 期望窗口峰值
T_SLOW = 1.50     # 期望窗口上沿
T_BREAK_CLEAN = 2.20   # 人标（完整序列）上 P(break) 越过 0.5 的位置

# ---- 生成模型参数（由 74 个人标回合内间隔拟合）----
ALPHA, THETA = 11.7, 0.084     # 单步间隔 Gamma
BE_MED, BE_SIG = 7.64, 0.75    # 回合间间隔 对数正态
PI_BREAK = 0.15                # 先验：机标间隔里有多少是回合间的
DETECT_RATE = 0.70                  # 当前击球检测率（v9 联合候选实测 70.3% @±0.35s）
TAU = 0.28                     # 决策阈值，标定方式：让 r=0.70 时断点 = 3.4s（实测最优）
KMAX = 10

_PMIN, _PMAX = 1e-4, 1 - 1e-4


def _gamma_pdf(x, k, th):
    from math import lgamma
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    ok = x > 0
    if ok.any():
        out[ok] = np.exp((k - 1) * np.log(x[ok]) - x[ok] / th - lgamma(k) - k * np.log(th))
    return out


def f_same(x, detect_rate=None):
    """机器观察到的「同一回合内」间隔密度（含漏检膨胀）"""
    r = DETECT_RATE if detect_rate is None else float(detect_rate)
    r = min(max(r, 0.15), 0.995)
    x = np.asarray(x, float)
    f = np.zeros_like(x)
    p = r
    for k in range(KMAX + 1):
        f += p * _gamma_pdf(x, ALPHA * (k + 1), THETA)
        p *= (1 - r)
    return f


def f_break(x):
    """回合间间隔密度（对数正态）"""
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    ok = x > 0
    z = (np.log(np.maximum(x[ok], 1e-6)) - np.log(BE_MED)) / BE_SIG
    out[ok] = np.exp(-0.5 * z * z) / (x[ok] * BE_SIG * np.sqrt(2 * np.pi))
    return out


def break_prob(dt, detect_rate=None, pi=None):
    """间隔 dt 秒、中间夹着回合边界的概率（对 dt 单调不减）"""
    r = DETECT_RATE if detect_rate is None else detect_rate
    pi = PI_BREAK if pi is None else pi
    d = np.atleast_1d(np.asarray(dt, float))
    fi, fb = f_same(d, r), f_break(d)
    p = pi * fb / (pi * fb + (1 - pi) * fi + 1e-30)
    p = np.clip(p, _PMIN, _PMAX)
    p = np.where(d < T_DOUBLE, p * 0.02, p)      # 0.45s 内不可能夹着回合边界
    return float(p[0]) if np.ndim(dt) == 0 else p


def same_prob(dt, detect_rate=None):
    return 1 - np.atleast_1d(break_prob(dt, detect_rate))


def cut_point(detect_rate=None, tau=None, lo=0.4, hi=20.0):
    """等价断点：P(break|Δ) 第一次超过 τ 的 Δ"""
    tau = TAU if tau is None else tau
    xs = np.arange(lo, hi, 0.01)
    p = break_prob(xs, detect_rate)
    k = np.flatnonzero(p >= tau)
    return float(xs[k[0]]) if len(k) else float(hi)


def suppress_double(times, scores=None, span=None):
    """<0.45s 内的两拍合并，保留更强的一个"""
    span = T_DOUBLE if span is None else span
    if not len(times):
        return [], ([] if scores is None else [])
    sc = np.ones(len(times)) if scores is None else np.asarray(scores, float)
    keep_t, keep_s = [], []
    for t, s in zip(np.asarray(times, float), sc):
        if keep_t and t - keep_t[-1] < span:
            if s > keep_s[-1]:
                keep_t[-1], keep_s[-1] = float(t), float(s)
            continue
        keep_t.append(float(t))
        keep_s.append(float(s))
    return keep_t, keep_s


def split_chains(times, gap=None, detect_rate=None, tau=None):
    """阈值式断链（替代 v7 的固定 GAP）"""
    gap = cut_point(detect_rate, tau) if gap is None else gap
    chains, cur = [], []
    for t in times:
        if cur and t - cur[-1] > gap:
            chains.append(cur)
            cur = []
        cur.append(t)
    if cur:
        chains.append(cur)
    return chains


def decode(times, scores=None, min_hits=2, detect_rate=None, tau=None,
           filled=None, filled_factor=0.35):
    """DP 最大似然切分：把击球序列切成若干回合。

        max  Σ_回合内 log(1-p(Δ))  +  Σ_边界 log p(Δ)   -  阈值偏置
        s.t. 每个回合至少 min_hits 拍

    tau 把「决策阈值」写进目标函数：τ<0.5 时更愿意切（合并代价大）。

    filled : 与 times[:-1] 等长的布尔数组，True = 该间隔里还有音频候选（只是被
             门控挡掉）→ 更可能是漏检而非回合边界，odds 打折。
    """
    t = np.asarray(times, float)
    n = len(t)
    if n == 0:
        return []
    if n < min_hits:
        return []
    tau = TAU if tau is None else float(np.clip(tau, 1e-3, 1 - 1e-3))
    dt = np.diff(t)
    p = np.clip(break_prob(dt, detect_rate), _PMIN, _PMAX)
    if filled is not None:
        f = np.asarray(filled, bool)
        if len(f) == len(dt) and f.any():
            odds = p / (1 - p) * np.where(f, filled_factor, 1.0)
            p = odds / (1 + odds)
    bias = np.log(tau / (1 - tau))          # 每次切一刀都要付 -log(τ/(1-τ))
    lp, lq = np.log(p), np.log(1 - p)

    neg = -1e18
    cq = np.concatenate([[0.0], np.cumsum(lq)])
    dp = np.full(n, neg)
    back = np.full(n, -1, int)
    start = np.full(n, 0, int)
    for j in range(min_hits - 1, n):
        best, bi, bs = neg, -1, 0
        for i in range(0, j - min_hits + 2):
            prev = 0.0 if i == 0 else dp[i - 1] + lp[i - 1] + bias
            if i > 0 and dp[i - 1] <= neg / 2:
                continue
            val = prev + (cq[j] - cq[i])
            if val > best:
                best, bi, bs = val, i - 1, i
        dp[j] = best
        back[j] = bi
        start[j] = bs
    segs, j = [], n - 1
    while j >= 0:
        i = start[j]
        segs.append(list(range(i, j + 1)))
        j = back[j]
    segs.reverse()
    return segs


def gap_report(segs, times):
    t = np.asarray(times, float)
    inside, between = [], []
    for k, s in enumerate(segs):
        inside.extend(np.diff(t[s]).tolist())
        if k + 1 < len(segs):
            between.append(float(t[segs[k + 1][0]] - t[s[-1]]))
    return dict(inside=np.array(inside), between=np.array(between),
                n_seg=len(segs), n_hit=sum(len(s) for s in segs))


if __name__ == '__main__':
    print('Δ → P(回合边界)，不同检测率下的等价断点（τ=0.35 / 0.5）')
    for r in (0.51, 0.65, 0.80, 0.90, 0.95):
        print('  r=%.2f   τ=.35 断点 %.2fs   τ=.50 断点 %.2fs   P(2.2)=%.2f  P(3.0)=%.2f'
              % (r, cut_point(r, .35), cut_point(r, .50), break_prob(2.2, r), break_prob(3.0, r)))
