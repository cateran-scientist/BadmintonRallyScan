"""诊断：为什么 45 个可闻击球里 14 个附近没有声音事件？

逐拍看：起音检测的响应值、频谱抬升、以及该拍前后有没有被别的检测吃掉。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
L = np.array(sorted(float(x) for x in d.get('landings') or []))
H, A, L = H[H < CLEAN_END], A[A < CLEAN_END], L[L < CLEAN_END]

x = np.load('sig/clean48_175s.npy')

# 1ms 步进 5ms 窗 RMS
w = int(0.005 * SR)
h = int(0.001 * SR)
n = 1 + (len(x) - w) // h
idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
e = np.sqrt((x[idx] ** 2).mean(1))
hop = 0.001

# 局部背景（0.3s 窗，跳过最近 2ms）
bw = 300
bg = np.empty_like(e)
for i in range(len(e)):
    a = max(0, i - bw)
    b = max(a + 1, i - 2)
    bg[i] = np.median(e[a:b])
ratio = 20 * np.log10((e + 1e-9) / (bg + 1e-9))

print('=== 逐拍诊断：可闻击球处的包络抬升(dB) ===')
print('拍时刻      抬升dB   附近±0.4s最大抬升   该处是否有检测事件')
z = np.load('sig/newlib2.npz', allow_pickle=True)
T, lab = z['t'], z['label']

miss = []
for a in A:
    i = int(a * 1000)
    loc = ratio[max(0, i - 400):i + 400]
    pk = float(loc.max())
    idx_near = np.flatnonzero(np.abs(T - a) <= 0.30)
    has = len(idx_near) > 0
    if not has:
        miss.append((a, pk))
    print('%7.2f   %6.1f   %8.1f        %s' % (
        a, float(ratio[i]), pk, ('是 ' + ','.join(lab[idx_near])) if has else '★无'))

print()
print('漏掉的 %d 拍，它们的抬升峰值分布：' % len(miss))
if miss:
    pks = np.array([m[1] for m in miss])
    print('  ', np.round(sorted(pks), 1).tolist())
    print('  中位 %.1f dB，最小 %.1f，最大 %.1f' % (np.median(pks), pks.min(), pks.max()))
    print('  其中抬升 > 9dB（阈值以上）但仍没被检出的：',
          sum(1 for p in pks if p > 9))

print()
print('=== 对照：全部事件的抬升峰值分布 ===')
allpk = []
for t in T:
    i = int(t * 1000)
    allpk.append(float(ratio[max(0, i - 20):i + 60].max()))
allpk = np.array(allpk)
for thr in (5, 7, 9, 11, 13):
    print('  抬升 > %2ddB 的事件数: %d' % (thr, (allpk > thr).sum()))
