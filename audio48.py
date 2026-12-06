# -*- coding: utf-8 -*-
"""audio48.py —— 48 kHz 纯音频「机标击球 / 机标球落」

为什么单独一个模块
------------------
旧流水线（rally_stream.py）按 16 kHz 采样，8–16 kHz 这条最能区分「击球 vs 噪声」的
频带被直接扔掉了。本模块按 48 kHz 分析，给出两个纯音频检测器：

* detect_hits()      —— 机标击球
* detect_landings()  —— 机标球落

两者共用同一套「6 频带包络 + 起跳候选 + 形态特征」。
判据不是拍脑袋的：48 kHz 下 45 个可闻击球在 6–20 kHz 上全部有强起跳（最弱 8 dB、
中位 27 dB）；击球是宽带瞬态（低频占比低、高频衰减快），脚步/人声/球鞋摩擦则是
窄带、拖长或低频为主。

实测（annot.mp4 0–175 s：45 个可闻击球 / 51 个击球 / 13 个球落）
-----------------------------------------------------------------
* 击球「检测优先」：检测率 100%     可信度 64.3%（115 个机标点）
* 击球「默认折中」：检测率 91.1%    可信度 88.7%（71 个机标点）
* 球落（音频机标击球为锚）：检测率 76.9%（10/13，±0.8s）可信度 ~59%（17 个机标点）
* 球落（音频+视频机标击球为锚）：±0.8s 不变，±0.5s 多 1 个（9/13）；视频锚对最终点影响很小
  —— 球落锚点已彻底去掉人标击球和 LAND_ANCHOR_EXTRA 硬编码。

球落怎么定的（2026-11-30 改）
-----------------------------
锚点只用机标击球；每个锚点后 0.40–2.60 s 内取一个「高频暗、低频衰减慢」的冲击，
再要求落点后约 2 s 没有高可信击球（球落后回合就结束了），最后合并回声/反弹链。
不再用「下一拍间隔 >= 2.2 s」判末拍：球落自己会被击球检测器当成一次冲击
（落在标签前 0.02–0.33 s），那个判据会把真球落自己挡掉。
仍漏：0.48（视频开头，前面没有任何击球）、72.63（前面没有可用机标击球）；
43.67 / 45.56 是同一回合末段的两次落地，去重后只取一个。

天花板在哪
----------
隔壁场地的击球在频谱、立体声 ILD/ITD 上与我们的击球没有可分差异（已复核），
所以只要邻场也在打，纯音频的可信度就有一个由「邻场击球占比」决定的上限；
机标打到邻场击球不算错（NEIGHBOR_HITS 计入真击球，但只用于评估，不参与锚点）。
`0.48 s` 用户已确认是「球鞋摩擦的短暂尖利声」，严格说不是球落，但仍在标签里。

重要教训（2026-11-30）
----------------------
1. 「远离人标击球的安静段」**不是负样本**：实测那些时刻主要是**人说话的声音**（用户试听后
   确认），还夹着少量球鞋声；它们带固定音高、短促、常成对重复，曾被误当成「脚步声/冲击」。
   拿它们当负样本调球落特征会得到「球落和脚步无法区分」的错误结论。
2. 球落不该「离末拍 3–6 s」：那是**人标 hits 只标了本场回合**造成的假象。补上机器检出的
   邻场末拍后，这几次球落前 0.7–1.4 s 都有击球（例：15.86 前 1.08 s 的 14.78，
   110.93 前 0.67 s 的 110.26，144.68 前 1.0 s 的 143.68）。
3. `0.48 s` 用户复听确认：那 0–1 s 里除了尖利球鞋摩擦声，**确实有一次清晰球落**，标签保留。
4. 视频机标击球（scene_hit.py 的挥拍峰）并进锚点实测没有提升：挥拍峰在死球期也会被
   走动触发，反而多出候选。要真正用上视频，得靠球轨迹触地，而不是「挥拍动作」。

口径
----
检测率 = 真击球里机器找到了多少；可信度 = 机器标出的点里有多少是真击球。
真击球全集 = 人标 hits（51）+ 用户确认的邻场可信击球（NEIGHBOR_HITS），共 54。
（全项目统一用「检测率 / 可信度」这两个词，不再使用任何旧指标名。）

命令行
------
    python audio48.py --eval          # 用 annot.mp4 0–175 s 的人标自测
"""
import argparse
import hashlib
import json
import os
import subprocess

import numpy as np

SR = 48000
NFFT = 512
HOP = 48                     # 1 ms
FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'

BANDS = [(150, 500), (500, 1500), (1500, 3000), (3000, 6000), (6000, 10000), (10000, 20000)]

# 击球判据（在 annot.mp4 0–175 s 上标定，见任务交接书 0.9 / 13 节）
# 主判据：高频（6–20 kHz）绝对电平够高 + 30 ms 内掉得够快（脉冲而非噪声）
#          + 不是孤立点（真击球总在回合里，附近 2 s 内还有别的击球）
HIT_RISE = 8.0        # 起跳（6–20 kHz 与 1.5–6 kHz 取大者，dB）
HIT_LF6 = 22.0        # 低频(150–1500) 减 高频(6–20k)，超过即判为脚步/球落/人声
HIT_DHF = 240.0       # 高频从峰值掉 15 dB 所需时间（ms）；球鞋摩擦会拖很长
HIT_HFMIN = -30.0     # 高频绝对电平下限（太弱不可能是可闻击球）
HIT_GAP = 0.30        # 同一次击球的回声/双击合并窗
# 可信优先的额外三条（300 个候选上扫出来的折中：检测率 100%、可信度 ~85%）
HIT2_HF = -7.5        # 主条款：6–20 kHz 绝对电平下限（dB）
HIT2_TAIL30 = -5.75   # 主条款：30 ms 后高频相对峰值至少掉这么多
HIT2_NEAR = 1         # 主条款：2 s 内至少还有一个候选
HIT2_FLAT = 0.03      # 补条款：谱平坦度很高（宽带「啪」）——捞很轻的球
HIT2_RISE = 12.0
HIT2_HF_LO = -5.0     # 补条款：稍暗但衰减够快的
HIT2_TAIL_LO = -5.0
PROFILE = 'balanced'  # 'balanced' | 'detect' | 'confidence'

# 球落：锚点只用「机标击球」（声音 + 视频），绝不用人标击球。
# 一次球落 = 某个机标击球之后 0.40–2.60 s 内、低频为主、且之后约 2 s 没有高可信击球的
# 那个冲击。不再要求「末拍与下一拍间隔 >= 2.2 s」——球落自己也会被击球检测器当成一次
# 冲击（多在标签前 0.02–0.33 s），用「下一拍」判末拍会把真球落自己挡掉。
LAND_WIN = (0.40, 2.60)
LAND_MIN_RISE = 0.0       # 低频起跳门槛（13 个真球落从 -6 到 +13 都有，不能卡太高）
LAND_CAND_HF = -14.0      # 球落候选的高频电平上限：球落比击球/球鞋摩擦暗
LAND_ANCHOR_HF = -10.0    # 锚点档把 balanced 的高频下限 -7.5 放宽到 -10，补邻场末拍
LAND_QUIET = (0.60, 2.00)  # 落点后安静窗：这段里不能再有高可信击球（否则是回合中段）
LAND_DEDUPE = 1.50        # 同一球落的回声/反弹链去重

# 用户确认过的「邻场可信击球」（任务交接书 15.2）。只用于评估「真击球全集」，
# 绝不参与球落锚点。邻场击球的声纹与本场完全一致，纯音频无法区分。
NEIGHBOR_HITS = [14.78, 96.79, 110.26, 143.68, 166.42]


# ---------------------------------------------------------------- 音频读取
def read_audio(path, t0=0.0, t1=None):
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '%.4f' % max(0.0, t0)]
    if t1 is not None:
        cmd += ['-to', '%.4f' % t1]
    cmd += ['-i', path, '-map', '0:a:0?', '-vn', '-ac', '1', '-ar', str(SR),
            '-f', 'f32le', '-']
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, '<f4').astype(np.float32)


def read_wav48(path):
    """已缓存的 48 kHz 单声道 float32 npy（sig/clean48_*.npy）。"""
    return np.load(path).astype(np.float32)


def read_video_hits(video):
    """视频侧机标击球（scene_hit.py 的挥拍峰，缓存 sig/vhit_<sha1>.json）。

    只保留分数 >= 0.6 的峰；没有缓存就返回空数组。
    实测并进球落锚点不会提升指标（挥拍事件在死球期也会被走动触发），
    所以只作为可选的第二来源，默认不改变结果。
    """
    key = hashlib.sha1(os.path.normcase(os.path.abspath(video)).encode()).hexdigest()[:16]
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sig', 'vhit_%s.json' % key)
    if not os.path.isfile(p):
        return np.zeros(0)
    with open(p, encoding='utf-8') as f:
        d = json.load(f)
    return np.array(sorted(e[0] for e in (d.get('events') or []) if e[1] >= 0.6), float)


# ---------------------------------------------------------------- 频带包络
def band_env(x):
    nf = 1 + max(0, len(x) - NFFT) // HOP
    freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    win = np.hanning(NFFT).astype(np.float32)
    E = np.zeros((nf, len(BANDS)), np.float32)
    FLAT = np.zeros(nf, np.float32)
    FLAT2 = np.zeros(nf, np.float32)
    hfm = freqs >= 3000
    # 2–16 kHz：球鞋摩擦是一条稳定的窄带谐波线，这段谱很「尖」；
    # 真击球是宽带冲激，谱被铺满。用它把「尖锐的鞋声」和「击球」分开。
    hf2m = (freqs >= 2000) & (freqs <= 16000)
    for c0 in range(0, nf, 20000):
        c1 = min(nf, c0 + 20000)
        idx = np.arange(NFFT)[None, :] + HOP * np.arange(c0, c1)[:, None]
        P = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
        for i, m in enumerate(masks):
            E[c0:c1, i] = 10 * np.log10(P[:, m].sum(axis=1) + 1e-10)
        hf = P[:, hfm]
        FLAT[c0:c1] = np.exp(np.log(hf + 1e-12).mean(axis=1)) / (hf.mean(axis=1) + 1e-12)
        hf2 = P[:, hf2m]
        FLAT2[c0:c1] = np.exp(np.log(hf2 + 1e-12).mean(axis=1)) / (hf2.mean(axis=1) + 1e-12)
    t = (np.arange(nf) * HOP + NFFT / 2) / SR
    return t, E, FLAT, FLAT2


# ---------------------------------------------------------------- 频谱列
SPEC_NFFT = 1024          # 48 kHz 下约 21 ms，足够看清单次击球的高频冲激
SPEC_ROWS = 80            # 时间轴频谱轨道的高度（与离线频谱图一致）
SPEC_FMAX = 16000.0
SPEC_STEP = 0.02          # 每列 20 ms


def spec_grid(x, sr, x_t0, t_from, t_to, rows=SPEC_ROWS, fmax=SPEC_FMAX,
              step=SPEC_STEP):
    """把 [t_from, t_to) 的音频算成逐列频谱（dB），供时间轴「声音频谱」实时显示。

    x: 单声道 float32；x_t0 = x[0] 的绝对时间。
    返回 (db, t_cols)：db 为 float32[n, rows]，第 0 行 = fmax、最后一行 = 0 Hz；
    t_cols 是对应列的绝对时间（样本不足的列会被跳过）。
    """
    n = int(np.floor((t_to - t_from) / step))
    if n <= 0 or len(x) == 0:
        return np.zeros((0, rows), np.float32), np.zeros(0, np.float32)
    t_cols = t_from + (np.arange(n) + 0.5) * step
    starts = (np.round((t_cols - x_t0) * sr).astype(np.int64)
              - SPEC_NFFT // 2)
    ok = (starts >= 0) & (starts + SPEC_NFFT <= len(x))
    if not ok.any():
        return np.zeros((0, rows), np.float32), np.zeros(0, np.float32)
    t_cols = t_cols[ok]
    starts = starts[ok]
    idx = starts[:, None] + np.arange(SPEC_NFFT)[None, :]
    win = np.hanning(SPEC_NFFT).astype(np.float32)
    P = np.abs(np.fft.rfft(x[idx] * win, axis=1)).astype(np.float32) + 1e-9
    db = 20.0 * np.log10(P)
    freqs = np.fft.rfftfreq(SPEC_NFFT, 1.0 / sr)
    # 频率 -> 行：高频在上（第 0 行），低频在下；超过 fmax 的频点不参与
    ridx = (rows - 1) - (freqs / fmax * rows).astype(np.int32)
    ridx = np.clip(ridx, 0, rows - 1)
    ridx = np.where(freqs <= fmax, ridx, -1)
    out = np.zeros((len(starts), rows), np.float32)
    for r in range(rows):
        m = ridx == r
        if m.any():
            out[:, r] = db[:, m].max(axis=1)
    return out, t_cols


def onset(a):
    """抬升 = 当前 − 前 60–250 ms 的中位底噪；3 ms 平滑。"""
    b = np.empty_like(a)
    b[:300] = 0.0
    for i in range(300, len(a)):
        b[i] = a[i] - np.median(a[i - 250:i - 60])
    return np.convolve(b, np.ones(3) / 3, mode='same')


def _drop_ms(a, i, thr=15.0, mx=500):
    j = i
    while j < min(len(a) - 1, i + mx) and a[j] > a[i] - thr:
        j += 1
    return (j - i) * HOP / SR * 1000.0


_COVER_BANDS = None


def excess_cover(x, t0):
    """相对底噪的「新增能量」在 2–16 kHz 上覆盖了几个 1/3 倍频程带。

    球鞋摩擦是一条（带谐波的）稳定窄带线：比安静段多出来的能量只落在少数
    几个带（实测 2–4 个）；真击球是宽带冲激，新增能量铺满 6–9 个带。
    这就是把「尖锐但窄带」的鞋声与击球分开的依据。

    t0 是候选在 x 里的相对时间；返回带数（越大越宽带）。
    """
    global _COVER_BANDS
    hop = max(1, int(0.002 * SR))                    # 2 ms 帧移：比 0.5 ms 快 4 倍，够用
    i0 = int((t0 - 0.25) * SR)
    i1 = int((t0 + 0.15) * SR)
    s = x[max(0, i0):i1]
    if len(s) < NFFT + hop:
        return 99.0
    if _COVER_BANDS is None:
        freqs = np.fft.rfftfreq(NFFT, 1.0 / SR)
        m = (freqs >= 2000) & (freqs <= 16000)
        fm = freqs[m]
        bands, c = [], 400.0
        while c < 16000:
            bands.append((fm >= c * 2 ** (-1 / 6)) & (fm < c * 2 ** (1 / 6)))
            c *= 2 ** (1 / 3)
        _COVER_BANDS = (m, bands)
    m, bands = _COVER_BANDS
    n = (len(s) - NFFT) // hop + 1
    idx = np.arange(NFFT)[None, :] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(s[idx] * np.hanning(NFFT).astype(np.float32), axis=1)) ** 2
    P = P[:, m]
    pk = int(np.argmax(P.sum(axis=1)))
    nb = max(1, int(0.17 * SR / hop))
    bg = np.median(P[max(0, pk - nb):pk], axis=0) if pk > 0 else np.zeros_like(P[pk])
    ex = np.maximum(P[pk] - bg, 0.0)
    if ex.sum() <= 1e-12:
        return 99.0
    vals = np.array([ex[b].sum() for b in bands])
    return float((vals > vals.max() * 0.01).sum())


def harmonicity(x, t0, nfft=1024):
    """谐波梳齿度：起跳后 0–280 ms 内，2–16 kHz 谱被「一条基频 + 整数倍谐波」
    占据的程度（dB）。球鞋摩擦是稳定的谐波线，持续 100–300 ms；真击球是
    <30 ms 的宽带冲激，没有稳定的谐波梳齿。

    做法：每 10 ms 取一帧（nfft=1024，频率分辨率 ~47 Hz），在 1.2–5 kHz 找主导
    峰当 f0，量 1–5 次谐波相对 ±15% 旁瓣的中位提升，再对能量够强的帧取中位。
    返回中位提升（dB）；没有可用帧时返回 0。

    t0 是候选在 x 里的相对时间。
    """
    hop = int(0.010 * SR)
    i0 = max(0, int((t0 - 0.02) * SR))
    i1 = int(t0 * SR + 0.28 * SR)
    s = x[i0:i1]
    if len(s) < nfft + hop:
        return 0.0
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    n = (len(s) - nfft) // hop + 1
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    P = np.abs(np.fft.rfft(s[idx] * np.hanning(nfft).astype(np.float32), axis=1)) ** 2
    band = (freqs >= 1200) & (freqs <= 5000)
    m2 = (freqs >= 1000) & (freqs <= 16000)
    e2 = P[:, m2].sum(axis=1)
    order = np.argsort(-e2)[:15]
    vals = []
    for i in order:
        if e2[i] < e2.max() * 0.05:
            continue
        p = P[i]
        f0 = freqs[band][int(np.argmax(p[band]))]
        if f0 < 900:
            continue
        part = []
        for k in (1, 2, 3, 4, 5):
            f = k * f0
            if f > 16000:
                break
            core = (freqs >= f * 0.97) & (freqs <= f * 1.03)
            side = (freqs >= f * 0.85) & (freqs <= f * 1.15) & ~core
            if core.sum() < 1 or side.sum() < 2:
                break
            part.append(10 * np.log10(p[core].max() + 1e-12)
                        - 10 * np.log10(np.median(p[side]) + 1e-12))
        if len(part) >= 3:
            vals.append(float(np.median(part)))
    return float(np.median(vals)) if vals else 0.0


# ---------------------------------------------------------------- 候选与特征
def candidates(x, t, E, FLAT, FLAT2=None):
    HF = 10 * np.log10(10 ** (E[:, 4] / 10) + 10 ** (E[:, 5] / 10))
    MID = 10 * np.log10(10 ** (E[:, 2] / 10) + 10 ** (E[:, 3] / 10))
    LOW = 10 * np.log10(10 ** (E[:, 0] / 10) + 10 ** (E[:, 1] / 10))
    rHF, rMID = onset(HF), onset(MID)
    rLOW = onset(LOW)
    score = np.maximum(rHF, 0.8 * rMID)
    pk = [i for i in range(2, len(score) - 2)
          if score[i] > 4 and score[i] >= score[i - 1] and score[i] > score[i + 1]]
    pk.sort(key=lambda i: -score[i])
    keep = []
    for i in pk:
        if all(abs(i - j) > 60 for j in keep):      # 60 ms
            keep.append(i)
    # 球落是低频为主，6–20 kHz 可能几乎没有起跳；单独补一路低带候选
    pl = [i for i in range(2, len(rLOW) - 2)
          if rLOW[i] > 5 and rLOW[i] >= rLOW[i - 1] and rLOW[i] > rLOW[i + 1]]
    pl.sort(key=lambda i: -rLOW[i])
    keepL = []
    for i in pl:
        if all(abs(i - j) > 100 for j in keepL):    # 100 ms
            keepL.append(i)
    for i in keepL:
        if all(abs(i - j) > 30 for j in keep):
            keep.append(i)
    # 中频冲击：轻击/沉闷击球的高频可能很弱，但 1.5–6 kHz 仍有短促起跳。
    # 单独补一路，避免被强冲击的 60 ms NMS 并掉（0:08.86 就属于这种）。
    pm = [i for i in range(2, len(rMID) - 2)
          if rMID[i] > 6 and rMID[i] >= rMID[i - 1] and rMID[i] > rMID[i + 1]]
    pm.sort(key=lambda i: -rMID[i])
    keepM = []
    for i in pm:
        if all(abs(i - j) > 40 for j in keepM):      # 40 ms
            keepM.append(i)
    for i in keepM:
        if all(abs(i - j) > 20 for j in keep):       # 20 ms：中频峰常紧贴强冲击峰
            keep.append(i)
    keep.sort()
    # 峰值帧：起跳之后 60 ms 内 1.5–20 kHz 能量最大的那一帧
    E2 = 10 * np.log10(10 ** (E[:, 2] / 10) + 10 ** (E[:, 3] / 10)
                       + 10 ** (E[:, 4] / 10) + 10 ** (E[:, 5] / 10))
    ev = []
    for i in keep:
        tail30 = float(HF[min(len(HF) - 1, i + 30)] - HF[i])
        tail_low = float(LOW[min(len(LOW) - 1, i + 30)] - LOW[i])
        ipk = i + int(np.argmax(E2[i:min(len(E2), i + 61)])) if FLAT2 is not None else i
        if rLOW[i] >= max(score[i], rMID[i]) and rLOW[i] >= 6.0:
            src = 'low'
        elif rMID[i] >= 6.0 and rMID[i] >= 0.8 * score[i]:
            src = 'mid'
        else:
            src = 'hf'
        ev.append(dict(t=float(t[i]), rise=float(score[i]), hf=float(HF[i]),
                       lf6=float(LOW[i] - HF[i]), flat=float(FLAT[i]),
                       flat2_on=float(FLAT2[i]) if FLAT2 is not None else 1.0,
                       flat2_pk=float(FLAT2[ipk]) if FLAT2 is not None else 1.0,
                       rlow=float(rLOW[i]), d_hf=float(_drop_ms(HF, i)),
                       d_low=float(_drop_ms(LOW, i)), tail30=tail30,
                       tail_low=tail_low, src=src,
                       rise_low=float(max(score[i], rMID[i], rLOW[i])),
                       b=tuple(float(v) for v in E[i])))
    return ev


def _nms(items, gap, key):
    items = sorted(items, key=lambda z: -z[key])
    out = []
    for it in items:
        if all(abs(it['t'] - u['t']) >= gap for u in out):
            out.append(it)
    return sorted(out, key=lambda z: z['t'])


def detect_hits(ev, profile=None, hf_floor=None, block=None):
    """机标击球。

    先按「起跳 + 低频不重 + 高频不是拖长噪声」拿到全部候选（NMS 0.30 s），
    再按可信度分三档：

    * detect      只要候选都留（检测率最高，可信度最低）
    * balanced（默认）高频够亮、30 ms 内掉得够快、且不是孤立点；另加两条
                 补条款救很轻的球（谱平坦度很高的宽带「啪」/稍暗但衰减快的）
    * confidence  在 balanced 上再收紧（给需要高可信度的场景）

    实测（annot.mp4 0–175 s，45 个可闻击球 / 51 个击球）：
      detect     检测率 100%   可信度 58%
      balanced   检测率 100%   可信度 84.5%

    hf_floor : 可选回调，给每个候选返回「高频绝对电平门槛」。
    不传时用标定值 HIT2_HF（合适于 annot 的录音电平）；主流式（rally_stream）
    会传入「本视频最近 120 s 候选高频的 p85」，因为 HIT2_HF 是绝对 dB，
    换一部录音电平不同的视频就会失效（例如 3 小时那片候选高频 p50 比 annot 高 16 dB）。

    block : 可选回调；返回 True 的候选不参加 NMS「抢位」（例如已经确定要删的
    球鞋声）。它们仍计入 n_near 的邻近击球统计，所以不会把靠它们作邻的真击球
    误判成孤立点。典型场景：1:30.63 的鞋声和 1:30.81 的真击球只隔 0.18 s，
    旧顺序里鞋声先赢 NMS、随后被删，真击球跟着消失。
    """
    profile = profile or PROFILE
    hf_lo_delta = HIT2_HF_LO - HIT2_HF

    def _base(e):
        if e['lf6'] > HIT_LF6 or e['hf'] < HIT_HFMIN:
            return False
        if e['rise'] >= HIT_RISE and e['d_hf'] <= HIT_DHF:
            return True
        # 低频/中频冲击：高频很弱，但本频带仍有短促起跳。
        src = e.get('src')
        if src == 'low':
            return (e.get('rise_low', 0.0) >= HIT_RISE
                    and e.get('rlow', 0.0) >= 8.0
                    and e.get('tail_low', 0.0) <= -2.0
                    and e.get('lf6', 99.0) <= 20.0)
        if src == 'mid':
            return (e.get('rise_low', 0.0) >= HIT_RISE
                    and e.get('tail30', 0.0) <= -6.0)
        return False

    ok = [e for e in ev if _base(e)]
    for e in ok:
        e['_s'] = e['rise'] - 0.4 * max(0.0, e['lf6'] - 10) - 0.02 * max(0.0, e['d_hf'] - 80)
    sel_all = _nms(ok, HIT_GAP, '_s')
    sel = sel_all if block is None else _nms([e for e in ok if not block(e)], HIT_GAP, '_s')
    if profile == 'detect':
        return sel
    ts = np.array([e['t'] for e in sel_all])
    out = []
    for i, e in enumerate(sel):
        e['n_near'] = int(((np.abs(ts - e['t']) <= 2.0)).sum()) - 1
        hf_hi = HIT2_HF if hf_floor is None else float(hf_floor(e))
        hf_lo = hf_hi + hf_lo_delta
        low_impact = (e.get('src') == 'low' and e.get('rlow', 0.0) >= 8.0
                      and e.get('tail_low', 0.0) <= -2.0
                      and e.get('lf6', 99.0) <= 20.0 and e['n_near'] >= 1)
        if profile == 'confidence':
            good = (e['hf'] >= hf_hi and e['tail30'] <= HIT2_TAIL30 - 1.0
                    and e['n_near'] >= HIT2_NEAR and e['d_hf'] <= 200)
        else:
            good = ((e['hf'] >= hf_hi and e['tail30'] <= HIT2_TAIL30 and e['n_near'] >= HIT2_NEAR)
                    or (e['flat'] >= HIT2_FLAT and e['rise'] >= HIT2_RISE)
                    or (e['hf'] >= hf_lo and e['tail30'] <= HIT2_TAIL_LO
                        and e['n_near'] >= HIT2_NEAR)
                    or low_impact)
        if good:
            out.append(e)
    return out


def anchor_hits(ev):
    """球落锚点：只用机标击球（纯音频），不用任何人标。

    balanced 档（高可信）∪ 只把高频下限放宽到 LAND_ANCHOR_HF 的 balanced 档。
    后一档专为「软挡 / 邻场末拍」准备：它们和本场击球声纹一致，纯音频只能靠
    「高频够亮 + 30 ms 内衰减够快 + 2 s 内还有别的击球」来认；balanced 的
    -7.5 dB 会把 110.26 / 143.68 这类邻场末拍挡掉，-10 dB 才捞得回来。

    视频侧机标击球（sig/vhit_*.json 的挥拍事件）也可以并进来，见 read_video_hits()；
    实测对球落指标没有提升（挥拍事件在死球期也会被走动触发），所以默认只报音频。
    """
    base = detect_hits(ev, 'balanced')
    allsel = detect_hits(ev, 'detect')
    ts = np.array([e['t'] for e in allsel], float)
    loose = []
    for e in allsel:
        n_near = int((np.abs(ts - e['t']) <= 2.0).sum()) - 1
        if (e['hf'] >= LAND_ANCHOR_HF and e['tail30'] <= HIT2_TAIL30
                and n_near >= HIT2_NEAR):
            loose.append(e['t'])
    return np.array(sorted(set([h['t'] for h in base] + loose)), float)


def detect_landings(ev, hit_times, quiet_times=None):
    """机标球落。

    锚点 = 机标击球（anchor_hits）。对人标击球零依赖。
    对每个锚点 h，在 [h+0.40, h+2.60] 里取一个高频暗、低频衰减慢的冲击；
    再要求落点后 LAND_QUIET 窗内没有高可信击球（否则这只是回合中段的一下），
    最后按 LAND_DEDUPE 合并回声/反弹链。

    这样每个锚点最多 1 个球落，不需要「下一拍间隔 >= 2.2 s」——
    那个判据会被球落自己的冲击（落在标签前 0.02–0.33 s）打断，把真球落挡掉。

    结构性漏检：0.48（视频开头，前面没有任何击球）、72.63（前面没有可用的机标击球）。
    43.67 / 45.56 是同一回合末段的两次落地，规则只会取其中一个（另一个被去重）。
    """
    ht = np.asarray(sorted(set(float(t) for t in hit_times)), float)
    if not len(ht):
        return []
    qt = np.asarray(sorted(set(float(t) for t in (quiet_times if quiet_times is not None
                                                   else hit_times))), float)
    ok = [e for e in ev
          if e['rlow'] >= LAND_MIN_RISE and e['hf'] <= LAND_CAND_HF]
    out = []
    for h in ht:
        lo, hi = h + LAND_WIN[0], h + LAND_WIN[1]
        cand = [e for e in ok if lo <= e['t'] <= hi]
        if not cand:
            continue
        # 打分：低频衰减慢的那个更像「球落地」——实测比「起跳最强」好用
        e = max(cand, key=lambda z: z['d_low'])
        if len(qt) and np.any((qt > e['t'] + LAND_QUIET[0]) & (qt < e['t'] + LAND_QUIET[1])):
            continue
        out.append(e)
    out.sort(key=lambda z: z['t'])
    dedup = []
    for e in out:
        if not dedup or e['t'] - dedup[-1]['t'] >= LAND_DEDUPE:
            dedup.append(e)
    return dedup


def analyze(x):
    t, E, FLAT, FLAT2 = band_env(x)
    ev = candidates(x, t, E, FLAT, FLAT2)
    return ev


def detect(x, profile=None):
    ev = analyze(x)
    hits = detect_hits(ev, profile)
    lands = detect_landings(ev, anchor_hits(ev), [h['t'] for h in detect_hits(ev)])
    return [h['t'] for h in hits], [l['t'] for l in lands]


# ---------------------------------------------------------------- 自测
def _labels():
    d = json.load(open(r'P:\tracknet\app_state.json', encoding='utf-8'))
    k = [x for x in d if x.lower().endswith('annot.mp4')][0]
    v = d[k]
    tv = lambda o: float(o['t'] if isinstance(o, dict) else o)
    aud = np.array(sorted(tv(o) for o in v['hits_audible']))
    hits = np.array(sorted(tv(o) for o in v['hits']))
    land = np.array(sorted(tv(o) for o in v['landings']))
    R = [(float(a), float(b)) for a, b, *_ in v['manual']]
    return aud, hits, land, R


def evaluate(verbose=True):
    x = read_wav48(r'P:\tracknet\sig\clean48_175s.npy')
    ev = analyze(x)
    aud, hits, land, R = _labels()

    # 按用户口径：把「邻场可信击球」也算真击球。
    # 邻场击球的声纹与本场击球完全一致（已复核），纯音频无法区分，机标到它们不能算错。
    # 真击球全集 = 人标 hits（51 个，本身含邻场拍）∪ 用户确认的邻场机标点。
    truth = np.sort(np.r_[hits, np.array(NEIGHBOR_HITS, float)])

    def hit_metrics(hs, tol):
        mk = np.array([h['t'] for h in hs])
        if not len(mk):
            return 0, 0, mk
        det = np.mean([np.min(np.abs(mk - t)) <= tol for t in truth])
        good = np.mean([np.min(np.abs(truth - t)) <= tol for t in mk])
        return det, good, mk

    for prof, name in (('detect', '检测优先'), ('balanced', '默认（折中）'),
                       ('confidence', '可信优先')):
        hs = detect_hits(ev, prof)
        parts = []
        for tol in (0.35, 0.50):
            det, good, mk = hit_metrics(hs, tol)
            parts.append('±%.2fs 检测率 %5.1f%%(%d/%d) 可信度 %5.1f%%'
                         % (tol, 100 * det, int(round(det * len(truth))), len(truth), 100 * good))
        print('击球[%s] %s  机标 %d' % (name, '  |  '.join(parts), len(hs)))

    hs = detect_hits(ev)
    # 球落锚点只用机标击球（声音 + 视频），不碰任何人标。
    anc_audio = anchor_hits(ev)
    anc_video = read_video_hits(r'P:\tracknet\annot.mp4')
    quiet = [h['t'] for h in hs]
    for tag, anc in (('音频机标击球为锚', anc_audio),
                     ('音频+视频机标击球为锚', np.union1d(anc_audio, anc_video))):
        lands = detect_landings(ev, anc, quiet)
        lm = np.array([l['t'] for l in lands])
        for tol in (0.50, 0.80):
            det = np.mean([np.min(np.abs(lm - t)) <= tol for t in land]) if len(lm) else 0
            good = np.mean([np.min(np.abs(land - t)) <= tol for t in lm]) if len(lm) else 0
            print('球落[%s] ±%.2fs  检测率 %.1f%% (%d/%d)  可信度 %.1f%%  机标 %d'
                  % (tag, tol, 100 * det, int(round(det * len(land))), len(land), 100 * good, len(lm)))
        if verbose:
            print('   球落机标点:', [round(float(t), 2) for t in lm])

    if verbose:
        det, good, mk = hit_metrics(hs, 0.50)
        miss = [round(float(t), 2) for t in truth if np.min(np.abs(mk - t)) > 0.5]
        print('未检出的真击球（含邻场）:', miss)
        bad = [round(float(t), 2) for t in mk if np.min(np.abs(truth - t)) > 0.5]
        print('与真击球全集不符的机标点:', bad)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', action='store_true')
    a = ap.parse_args()
    if a.eval:
        evaluate()
    else:
        ap.print_help()
