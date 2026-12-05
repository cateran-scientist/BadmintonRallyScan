"""量出人标时刻与声音峰值的系统性偏移。

用户说「对同一次击球，我标的时间点也不尽相同，会有一定的误差」——
需要确认这个误差是随机的（人的抖动）还是有系统偏移（反应延迟）。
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
x = np.load('sig/clean48_175s.npy')

w, h = int(0.005 * SR), int(0.001 * SR)
n = 1 + (len(x) - w) // h
idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
e = np.sqrt((x[idx] ** 2).mean(1))
bw = 300
bg = np.empty_like(e)
for i in range(len(e)):
    a = max(0, i - bw); b = max(a + 1, i - 2)
    bg[i] = np.median(e[a:b])
ratio = 20 * np.log10((e + 1e-9) / (bg + 1e-9))

# 每拍在 ±0.6s 内找抬升峰值的位置
offs = []
peaks = []
for a in A:
    i0 = max(0, int((a - 0.6) * 1000))
    i1 = min(len(ratio), int((a + 0.6) * 1000))
    seg = ratio[i0:i1]
    k = int(np.argmax(seg))
    off = (i0 + k) / 1000.0 - a
    offs.append(off)
    peaks.append(float(seg[k]))

offs = np.array(offs)
peaks = np.array(peaks)
print('=== 抬升峰值相对人标时刻的偏移 ===')
print('  中位 %+.3f s   均值 %+.3f s   标准差 %.3f s' % (np.median(offs), offs.mean(), offs.std()))
print('  p10 %+.3f  p90 %+.3f  最小 %+.3f  最大 %+.3f'
      % (np.percentile(offs, 10), np.percentile(offs, 90), offs.min(), offs.max()))
print('  偏移在 -0.1~+0.1s 内的: %d/%d' % (int(((offs > -0.1) & (offs < 0.1)).sum()), len(offs)))
print('  偏移 > +0.1s（人标晚于声音）: %d' % int((offs > 0.1).sum()))
print('  偏移 < -0.1s（人标早于声音）: %d' % int((offs < -0.1).sum()))

print()
print('=== 偏移直方图 ===')
hist, edges = np.histogram(offs, bins=24, range=(-0.6, 0.6))
for i in range(len(hist)):
    print('  %+.2f~%+.2f  %s %d' % (edges[i], edges[i + 1], '#' * hist[i], hist[i]))

print()
print('=== 若把峰值位置当作「真实击球时刻」，与可闻击球配对 ===')
# 用峰值位置重建击球时刻，再跟人标配对，看误差是否收敛
print('  偏移绝对值 中位 %.3f s，p90 %.3f s' % (np.median(np.abs(offs)), np.percentile(np.abs(offs), 90)))

# 对照：全部「所有击球」(含轻的)
H = np.array(sorted(float(x) for x in d.get('hits') or []))
H = H[H < CLEAN_END]
offs_h = []
for a in H:
    i0 = max(0, int((a - 0.6) * 1000)); i1 = min(len(ratio), int((a + 0.6) * 1000))
    seg = ratio[i0:i1]
    offs_h.append((i0 + int(np.argmax(seg))) / 1000.0 - a)
offs_h = np.array(offs_h)
print('  全部击球(含轻) 偏移中位 %+.3f s，标准差 %.3f s' % (np.median(offs_h), offs_h.std()))
