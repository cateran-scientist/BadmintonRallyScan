# -*- coding: utf-8 -*-
"""0~2 秒细看：用户确认「0s~0.5s 有响亮球鞋声」，把它在频域上钉死。

目的：
  1) 找出这段球鞋声的确切起止时刻（不是拍脑袋的 0.25/0.35/0.45/0.55）；
  2) 打印这段时间的逐频带能量表，看它到底长什么样（哪个频带突出、持续多久）。
输出：sig/fq0.npz（球鞋事件的时刻 + 特征），供 _fq1.py 使用。
"""
import json
import numpy as np

SR = 48000
NFFT = 512          # 10.7ms 窗
HOP = 64            # 1.33ms 步进

x = np.load('sig/clean48_175s.npy').astype(np.float64)

# ---------- 时频图 ----------
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)).T   # (nfreq, nfr)
f = np.fft.rfftfreq(NFFT, 1 / SR)
ft = (np.arange(nf) * HOP + NFFT / 2) / SR

# 32 个 log 频带
NB = 32
edges = np.exp(np.linspace(np.log(150), np.log(14000), NB + 1))
bidx = []
for i in range(NB):
    m = (f >= edges[i]) & (f < edges[i + 1])
    if m.any():
        bidx.append(np.flatnonzero(m))
BP = np.array([SP[b].sum(0) for b in bidx])        # (NB, nfr) 能量
BPl = 10 * np.log10(BP + 1e-12)

print('=== 0~2.0s：每 20ms 一行的宽带能量（dB 相对全段中位）===')
bg = np.median(BPl, axis=1)
rows = []
for t in np.arange(0.0, 2.0, 0.02):
    i = int(round(t / (HOP / SR)))
    if i >= nf:
        break
    v = BPl[:, i] - bg
    rows.append((t, v.max(), v.mean(), v[16:].mean(), v[:8].mean()))
for t, mx, mn, hf, lf in rows:
    print('  %5.2fs  最强频带 %+6.1f  平均 %+6.1f  高频段 %+6.1f  低频段 %+6.1f  %s'
          % (t, mx, mn, hf, lf, '#' * int(max(0, mx) / 2)))

print()
print('=== 0~1.0s 频带表（每 50ms 一行，dB 绝对值）===')
print('      t   ', ' '.join('%5d' % int(np.sqrt(edges[i] * edges[i + 1])) for i in range(NB)))
for t in np.arange(0.0, 1.0, 0.05):
    i = int(round(t / (HOP / SR)))
    if i >= nf:
        break
    print('  %5.2fs ' % t, ' '.join('%5.1f' % v for v in BPl[:, i]))

# ---------- 找球鞋事件 ----------
# 判据：高频段（>3kHz，即索引 16 以上）抬升 且 低频段抬升小 → 摩擦声
hf_r = BPl[16:, :] - bg[16:, None]
lf_r = BPl[:8, :] - bg[:8, None]
score = hf_r.mean(0) - lf_r.mean(0)
thr = np.percentile(score, 99.0)
print()
print('高频占优分数的 99 分位 = %.1f dB' % thr)

sel = np.flatnonzero(score > thr)
# 合并成事件
events = []
if len(sel):
    st = sel[0]; pv = sel[0]
    for i in sel[1:]:
        if i - pv > 40:            # 间隔 > 53ms 就算两个事件
            events.append((st, pv))
            st = i
        pv = i
    events.append((st, pv))

print()
print('=== 高频占优事件（可能是球鞋摩擦声）===')
shoe = []
for a, b in events:
    t0 = ft[a]; t1 = ft[b]
    pk = a + int(np.argmax(score[a:b + 1]))
    dur = t1 - t0
    print('  %.3f ~ %.3f s  持续 %.0f ms  峰值分数 %.1f dB' % (t0, t1, dur * 1000, score[pk]))
    shoe.append((float(t0), float(t1), float(ft[pk])))

np.savez('sig/fq0.npz', edges=edges, ft=ft[:5000], BPl=BPl[:, :5000],
         shoe=np.array(shoe) if shoe else np.zeros((0, 3)))
print()
print('已存 sig/fq0.npz')
