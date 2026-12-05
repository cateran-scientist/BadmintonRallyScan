"""系统性的特征 hunt：从「冲击 vs 持续」的物理本质出发。

核心假设：击球 = 从安静中爆发的瞬态（峰值前 12ms 几乎没声音）
          球鞋/人声/观众 = 持续的能量（峰值前已经有声）

所以关键特征是「起振比」：
  attack = 20log10(峰值 / 峰值前 12ms 的均方根)
  snr    = 20log10(峰值 / 本地背景(前 300ms 中位))

逐个测 AUC，选出真正有判别力的。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
H = H[H < CLEAN_END]
L = np.array(sorted(float(x) for x in d.get('landings') or []))
L = L[L < CLEAN_END]
M = [r for r in (d.get('manual') or []) if r[0] < CLEAN_END]

x = np.load('sig/clean48_175s.npy')

# 1ms 步进、2ms 窗 的 RMS 包络（比之前细）
W = int(0.002 * SR)
STEP = SR // 1000                     # 1ms = 48 个样本
n = 1 + (len(x) - W) // STEP
idx = np.arange(W)[None, :] + STEP * np.arange(n)[:, None]
E = np.sqrt((x[idx] ** 2).mean(1))
print('包络 %d 帧（1ms 步进，%.1f 秒）' % (len(E), len(E) / 1000.0))

# 候选（复用 final_feat 的宽带抬升候选）
z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; distA = z['distA']

body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True
far = (~body) & (distA > 1.2)

# ---- 为每个候选算新特征 ----
rows = []
for t in TP:
    i = int(round(t * 1000))       # 包络帧号
    if i < 400 or i + 200 > len(E):
        continue
    pk = i
    # 峰值前后的均方根
    pre = float(np.sqrt((E[pk - 12:pk] ** 2).mean()))
    post = float(np.sqrt((E[pk + 3:pk + 20] ** 2).mean()))
    bg = float(np.median(E[pk - 320:pk - 40]))
    peak = float(E[pk])
    if peak <= 0:
        continue
    rows.append((float(t),
                 20 * np.log10((peak + 1e-9) / (pre + 1e-9)),      # 起振比
                 20 * np.log10((peak + 1e-9) / (bg + 1e-9)),      # 信噪比
                 post / max(pre, 1e-9),                            # 后/前 能量比
                 float(E[pk - 12:pk].max()),                        # 前 12ms 最大
                 float(E[pk:pk + 30].max()),                        # 后 30ms 最大
                 bg, peak))
FT = np.array([r[0] for r in rows])
ATT = np.array([r[1] for r in rows])
SNR = np.array([r[2] for r in rows])
PR = np.array([r[3] for r in rows])
PREMAX = np.array([r[4] for r in rows])
POSTMAX = np.array([r[5] for r in rows])
BG = np.array([r[6] for r in rows])
PK = np.array([r[7] for r in rows])
print('算出特征 %d 个' % len(FT))


def auc(a, b):
    if len(a) == 0 or len(b) == 0:
        return .5
    v = np.r_[a, b]
    o = np.argsort(v); r = np.empty(len(v)); r[o] = np.arange(1, len(v) + 1)
    s = v[o]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


# 标签对齐到新的索引
m_body = np.zeros(len(FT), bool)
for a in A:
    near = np.flatnonzero(np.abs(FT - a) <= 0.30)
    if len(near):
        m_body[near[np.argmax(PK[near])]] = True
m_far = np.zeros(len(FT), bool)
for t, dist in zip(TP, distA):
    i = int(np.argmin(np.abs(FT - t)))
    if dist > 1.2:
        m_far[i] = True
m_far &= ~m_body

print()
print('=== 新特征的单特征 AUC（击球本体 vs 远处干扰）===')
for name, v in (('起振比attack', ATT), ('信噪比snr', SNR), ('后/前能量比', PR),
                 ('前12ms最大', PREMAX), ('后30ms最大', POSTMAX),
                 ('背景bg', BG), ('峰值peak', PK),
                 ('峰值/背景', 20 * np.log10((PK + 1e-9) / (BG + 1e-9)))):
    print('  %-14s AUC=%.3f  击球中位 %8.2f  干扰中位 %8.2f'
          % (name, auc(v[m_body], v[m_far]), np.median(v[m_body]), np.median(v[m_far])))

print()
print('=== 「起振比」阈值扫描 ===')
print('  attack>=  检出  命中可闻  检测率   可信度   误报')
serves = []
for r in M:
    c = H[(H >= r[0] - 0.3) & (H <= r[0] + 0.8)]
    if len(c):
        serves.append(float(c[0]))
eval_hits = np.array([a for a in A if not any(abs(a - s) < 0.35 for s in serves)])
for th in (0, 3, 6, 9, 12, 15, 18, 21, 24):
    sel = ATT >= th
    st_ = FT[sel]
    if len(st_) == 0:
        continue
    tp = sum(1 for a in eval_hits if np.min(np.abs(st_ - a)) <= 0.30)
    good = sum(1 for t in st_ if np.min(np.abs(A - t)) <= 0.30)
    print('  %8.1f  %4d  %3d/%d  %5.1f%%  %5.1f%%  %4d'
          % (th, len(st_), tp, len(eval_hits), 100 * tp / len(eval_hits),
             100 * good / len(st_), len(st_) - good))

np.savez('sig/attack.npz', t=FT, att=ATT, snr=SNR, pr=PR, premax=PREMAX,
         postmax=POSTMAX, bg=BG, pk=PK, body=m_body, far=m_far)
