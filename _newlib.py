"""用校对后的新标注重建学习库。

两套标注：
  H = 所有击球（50 拍，含很轻的）—— app_state.hits
  A = 可闻击球（45 拍）           —— app_state.hits_audible
  L = 球落（13 个）               —— app_state.landings
锚点：
  0.2-0.7s = 用户确认的「非常响亮球鞋声」（几乎无其他声音）

输出 sig/newlib.npz：每个事件的时刻 + 类别标签 + 特征。
"""
import json
import os
import numpy as np

SR = 48000
CLEAN_END = 175.0

# ---- 读标注 ----
st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
L = np.array(sorted(float(x) for x in d.get('landings') or []))
H = H[H < CLEAN_END]
A = A[A < CLEAN_END]
L = L[L < CLEAN_END]

print('所有击球 %d  可闻击球 %d  球落 %d（限前 %.0fs）' % (len(H), len(A), len(L), CLEAN_END))

# 两套一减 = 太轻、听不见的击球
light = np.array([h for h in H if np.min(np.abs(A - h)) > 0.5])
print('太轻听不见的击球 %d 个: %s' % (len(light), np.round(light, 2).tolist()))

# 配对误差：可闻击球与所有击球里最近的差
diffs = []
for a in A:
    if len(H):
        diffs.append(float(H[np.argmin(np.abs(H - a))] - a))
diffs = np.array(diffs)
print('两套标注的配对差 中位 %.3fs  p90 %.3fs  最大 %.3fs'
      % (np.median(diffs), np.percentile(np.abs(diffs), 90), np.abs(diffs).max()))

# ---- 载入音频 ----
x = np.load('sig/clean48_175s.npy')


def env(x, win_ms=5.0, hop_ms=1.0):
    """5ms 窗 RMS 包络（1ms 步进），够分辨冲击 vs 摩擦。"""
    w = int(win_ms * SR / 1000)
    h = int(hop_ms * SR / 1000)
    n = 1 + (len(x) - w) // h
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    e = np.sqrt((x[idx] ** 2).mean(1))
    return e, h / SR


def detect_onsets(e, hop, thr_db=9.0, min_gap_ms=60):
    """包络上的起音检测（局部背景对比）。"""
    w = max(3, int(0.30 / hop))
    bg = np.empty_like(e)
    for i in range(len(e)):
        a = max(0, i - w)
        b = max(a + 1, i - 2)
        bg[i] = np.median(e[a:b])
    ratio = 20 * np.log10((e + 1e-9) / (bg + 1e-9))
    out = []
    last = -1.0
    for i in np.flatnonzero(ratio > thr_db):
        t = i * hop
        if t - last < min_gap_ms / 1000.0:
            continue
        out.append(t)
        last = t
    return np.array(out), ratio


e, hop = env(x)
ons, ratio = detect_onsets(e, hop)
t_ons = ons
print('起音检测: %d 个事件（阈 %.0f dB）' % (len(t_ons), 9.0))

# ---- 事件特征 ----
NFFT = 1024
W = np.hanning(NFFT)
f = np.fft.rfftfreq(NFFT, 1 / SR)


def event_features(t0, pre_ms=60.0, post_ms=120.0):
    """事件特征：频带抬升谱 + 时域冲击性 + 高频占比。"""
    i0 = int(max(0, (t0 - pre_ms / 1000) * SR))
    i1 = int(min(len(x), (t0 + post_ms / 1000) * SR))
    b0 = int(max(0, (t0 - 0.35) * SR))
    b1 = int(max(1, (t0 - pre_ms / 1000) * SR))
    if i1 - i0 < NFFT or b1 - b0 < NFFT:
        return None
    # 截取固定长度 NFFT 的分析帧（不足则补零），保证 rfft 维度一致
    def frame(a, b):
        seg = x[a:b]
        if len(seg) < NFFT:
            seg = np.pad(seg, (0, NFFT - len(seg)))
        return np.abs(np.fft.rfft(seg[:NFFT] * W, n=NFFT)) ** 2
    cur = frame(i0, i1)
    pre = frame(b0, b1)
    m = (f >= 150) & (f < 12000)
    d = 10 * np.log10((cur[m] + 1e-12) / (pre[m] + 1e-12))
    d = np.clip(d, -30, 60)
    fm = f[m]
    nb = 20
    ef = np.geomspace(150, 12000, nb + 1)
    bands = np.array([d[(fm >= ef[i]) & (fm < ef[i + 1])].mean() for i in range(nb)])
    pw = cur[m] + 1e-12
    centroid = float((fm * pw).sum() / pw.sum())
    flat = float(np.exp(np.log(pw).mean()) / pw.mean())
    tot = float((10 ** (d / 10.0)).sum())
    hf = float((10 ** (d[fm >= 3500] / 10.0)).sum() / max(tot, 1e-12))
    lf = float((10 ** (d[fm < 1200] / 10.0)).sum() / max(tot, 1e-12))

    # 时域冲击性：包络上升时间（毫秒）+ 峰值前后能量比
    # e 是 1ms 步进的包络，索引 = 样本号 / (SR/1000)
    a = int(max(0, (t0 - 0.05) * SR))
    b = int(min(len(x), (t0 + 0.10) * SR))
    ia = int(a * 1000.0 / SR)
    ib = int(b * 1000.0 / SR)
    ea = e[ia:ib] if ib > ia else np.array([])
    if len(ea) < 20:
        return None
    pk = int(np.argmax(ea))
    thr = ea[pk] * 0.35
    lo = pk
    while lo > 0 and ea[lo] > thr:
        lo -= 1
    rise_ms = (pk - lo) * hop * 1000.0
    pre_e = float(ea[:pk + 1].sum())
    post_e = float(ea[pk:].sum())
    sharpness = float(post_e / max(pre_e, 1e-9))
    dur_ms = float((ea > thr).sum() * hop * 1000.0)
    return dict(bands=bands, centroid=centroid, flat=flat, hf=hf, lf=lf,
                dmax=float(d.max()), dmean=float(d.mean()),
                rise_ms=rise_ms, sharpness=sharpness, dur_ms=dur_ms,
                level_db=float(20 * np.log10(np.sqrt((x[i0:i1] ** 2).mean()) + 1e-9)))


# ---- 给事件打标签 ----
def nearest(arr, t, tol):
    if len(arr) == 0:
        return None
    i = int(np.argmin(np.abs(arr - t)))
    return float(arr[i]) if abs(arr[i] - t) <= tol else None


TOL = 0.30
rows = []
for t in t_ons:
    ft = event_features(float(t))
    if ft is None:
        continue
    h = nearest(H, t, TOL)
    a = nearest(A, t, TOL)
    l = nearest(L, t, TOL)
    if h is not None and a is not None:
        lab = 'AUD'          # 可闻击球 = 目标正样本
    elif h is not None:
        lab = 'LIGHT'        # 击球但太轻（听不见）
    elif l is not None:
        lab = 'LAND'         # 球落地
    else:
        lab = 'OTHER'        # 其它（球鞋/人声/观众）
    ft['t'] = float(t)
    ft['label'] = lab
    rows.append(ft)

# 锚点：用户确认的响亮球鞋声（0.2-0.7s）
for t0 in (0.25, 0.35, 0.45, 0.55):
    ft = event_features(t0)
    if ft:
        ft['t'] = t0
        ft['label'] = 'SHOE0'
        rows.append(ft)

print('\n事件库: %d 个' % len(rows))
from collections import Counter
for k, v in Counter([r['label'] for r in rows]).most_common():
    print('  %-6s %d' % (k, v))

np.savez('sig/newlib.npz',
         t=np.array([r['t'] for r in rows]),
         label=np.array([r['label'] for r in rows]),
         bands=np.array([r['bands'] for r in rows]),
         centroid=np.array([r['centroid'] for r in rows]),
         flat=np.array([r['flat'] for r in rows]),
         hf=np.array([r['hf'] for r in rows]),
         lf=np.array([r['lf'] for r in rows]),
         dmax=np.array([r['dmax'] for r in rows]),
         dmean=np.array([r['dmean'] for r in rows]),
         rise_ms=np.array([r['rise_ms'] for r in rows]),
         sharpness=np.array([r['sharpness'] for r in rows]),
         dur_ms=np.array([r['dur_ms'] for r in rows]),
         level_db=np.array([r['level_db'] for r in rows]))
print('已存 sig/newlib.npz')
