"""画击球本体 vs 远处强干扰 的波形叠加图（峰值对齐），用眼睛找差别。

画法：每个事件按峰值对齐、归一化到峰值 1，取峰值前 20ms ~ 后 60ms 的平均波形。
"""
import json
import numpy as np
import cv2

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]

x = np.load('sig/clean48_175s.npy')
z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; distA = z['distA']

body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True
far = (~body) & (distA > 1.2)

PRE, POST = int(0.020 * SR), int(0.060 * SR)
L = PRE + POST


def wave_aligned(t, peak_offset=0):
    """峰值对齐后的归一化波形。peak_offset: 峰值在片段中的位置（样本）"""
    i0 = max(0, int(t * SR) - peak_offset)
    if i0 + L > len(x):
        return None
    seg = x[i0:i0 + L].astype(np.float64)
    pk = np.abs(seg).max()
    if pk < 1e-6:
        return None
    return seg / pk


def stack(times, peak_offset):
    ws = []
    for t in times:
        w = wave_aligned(float(t), peak_offset)
        if w is not None:
            ws.append(w)
    if not ws:
        return None
    return np.array(ws)


# 找每个事件真正的峰值位置
def true_peak(t):
    i0 = max(0, int((t - 0.15) * SR))
    i1 = min(len(x), int((t + 0.15) * SR))
    seg = np.abs(x[i0:i1])
    if len(seg) == 0:
        return t, int(0.02 * SR)
    k = int(np.argmax(seg))
    return (i0 + k) / SR, k


hit_t, far_t = [], []
for i in np.flatnonzero(body):
    tp, _ = true_peak(TP[i])
    hit_t.append(tp)
for i in np.flatnonzero(far & (LEVEL >= 0.05)):
    tp, _ = true_peak(TP[i])
    far_t.append(tp)
print('击球 %d 个，远处强干扰 %d 个' % (len(hit_t), len(far_t)))

OFF = int(0.012 * SR)     # 峰值放在片段前 12ms 处
WH = stack(hit_t, OFF)
WF = stack(far_t, OFF)
mh = WH.mean(0); mf = WF.mean(0)
print('平均波形长度 %d 样本' % L)

# 画图
W, H = 1200, 700
img = np.full((H, W, 3), 22, np.uint8)
ms = np.arange(L) / SR * 1000
off_ms = (np.arange(L) - OFF) / SR * 1000


def panel(y0, m, color, title, scale=1.0):
    # 波形（上下对称）
    base = y0 + 140
    amp = 100
    pts = []
    for i in range(0, L, 2):
        v = float(m[i]) * amp * scale
        pts.append((int(20 + (i / L) * (W - 40)), int(base - v)))
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, 2)
    for i in range(len(pts) - 1):
        cv2.line(img, (pts[i][0], base + int(pts[i][1] - base)),
                 (pts[i + 1][0], base + int(pts[i + 1][1] - base)), color, 2)
    cv2.line(img, (20, base), (W - 20, base), (80, 80, 80), 1)
    x0 = int(20 + (OFF / L) * (W - 40))
    cv2.line(img, (x0, base - 120), (x0, base + 120), (60, 60, 200), 1)
    cv2.putText(img, title, (20, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(img, '0 ms (peak)', (x0 - 40, y0 + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 200), 1)
    for t_ms in (-20, -10, 0, 10, 20, 30, 40, 50):
        xx = int(20 + ((OFF + t_ms / 1000 * SR) / L) * (W - 40))
        if 20 <= xx <= W - 20:
            cv2.line(img, (xx, base + 118), (xx, base + 126), (140, 140, 140), 1)
            cv2.putText(img, '%d' % t_ms, (xx - 8, base + 142), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 160, 160), 1)


panel(20, mh, (80, 200, 255), 'HIT (41 hits) - mean waveform')
panel(370, mf, (120, 200, 120), 'FAR interference (%d) - mean waveform' % len(far_t))

# 叠加对比图
base = H - 180
amp = 90
for m, color, off in ((mh, (80, 200, 255), 0), (mf, (120, 200, 120), 0)):
    pts = [(int(20 + (i / L) * (W - 40)), int(base - float(m[i]) * amp)) for i in range(0, L, 2)]
    for i in range(len(pts) - 1):
        cv2.line(img, pts[i], pts[i + 1], color, 2)
cv2.line(img, (20, base), (W - 20, base), (80, 80, 80), 1)
x0 = int(20 + (OFF / L) * (W - 40))
cv2.line(img, (x0, base - 100), (x0, base + 100), (60, 60, 200), 1)
cv2.putText(img, 'OVERLAY  yellow=HIT  green=interference', (20, H - 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
cv2.putText(img, 't=0 is the loudest sample', (x0 + 8, H - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 60, 200), 1)

cv2.imwrite('sig/wavecmp.png', img)
print('已存 sig/wavecmp.png')

# 数值：几个关键时刻的能量占比
def energy_profile(m):
    e = m ** 2
    return dict(
        pre20=float(e[:int(0.020 * SR)].sum() / e.sum()),
        pre10=float(e[:int(0.010 * SR)].sum() / e.sum()),
        post10=float(e[OFF + int(0.010 * SR):OFF + int(0.020 * SR)].sum() / e.sum()),
        post20_60=float(e[OFF + int(0.020 * SR):].sum() / e.sum()),
        tail40_80=float(e[OFF + int(0.040 * SR):].sum() / e.sum()),
    )


print()
print('=== 平均波形的能量分布（占总能量比例）===')
eh, ef = energy_profile(mh), energy_profile(mf)
for k in eh:
    print('  %-10s 击球 %6.3f   干扰 %6.3f' % (k, eh[k], ef[k]))
