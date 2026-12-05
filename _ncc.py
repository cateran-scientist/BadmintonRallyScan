"""用「击球声模板库」做匹配滤波 —— 这才是声纹学习的正统做法。

思路：
  1. 从 41 个人标可闻击球提取波形模板（各自的冲击片段）
  2. 在整段音频上滑动，逐个模板算归一化互相关（NCC）
  3. 峰值高 = 像某个击球

这一步能利用时域形状（冲击 vs 摩擦），之前单帧统计量抓不住的东西。

同时分析远处干扰的时间分布，判断是不是回声。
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

# ---------- 提取模板 ----------
# 击球本体：在 ±0.25s 内找能量峰值，取峰值前 8ms ~ 后 25ms（冲击片段）
def body_window(t, half=0.25):
    i0 = max(0, int((t - half) * SR))
    i1 = min(len(x), int((t + half) * SR))
    if i1 - i0 < 4000:
        return None
    seg = x[i0:i1]
    a = int(0.0005 * SR)
    env = np.sqrt(np.convolve(seg ** 2, np.ones(a) / a, mode='same'))
    pk = int(np.argmax(env))
    # 起点：峰值往前找 8ms
    st_ = max(0, pk - int(0.008 * SR))
    return st_, pk


TPL_LEN = int(0.030 * SR)      # 30ms 模板
templates = []
tpl_t = []
for t in A:
    r = body_window(t)
    if r is None:
        continue
    st_, pk = r
    # 以峰值为锚点：取 [pk-6ms, pk+24ms]
    a = max(0, pk - int(0.006 * SR))
    b = min(len(x), a + TPL_LEN)
    if b - a < TPL_LEN:
        continue
    tpl = x[a:b].astype(np.float64)
    n = np.linalg.norm(tpl)
    if n < 1e-9:
        continue
    templates.append(tpl / n)
    tpl_t.append(t)
templates = np.array(templates)
print('模板 %d 个（每个 %d 样本 = %.0f ms）' % (len(templates), TPL_LEN, TPL_LEN / SR * 1000))

# ---------- NCC 匹配：只在候选点上算，不用全长 FFT ----------
z = np.load('sig/final_feat.npz', allow_pickle=True)
CP = z['t']           # 候选时刻（宽带抬升挑出来的）
print('候选点 %d 个' % len(CP))

n = len(x)
xf = x.astype(np.float64)
E = np.convolve(xf ** 2, np.ones(TPL_LEN), mode='same')     # 滑动能量
best = np.full(len(CP), -2.0)
best_tpl = np.zeros(len(CP), int)
for k, tpl in enumerate(templates):
    for ci, t in enumerate(CP):
        a = int(t * SR) - int(0.006 * SR)
        if a < 0 or a + TPL_LEN > n:
            continue
        seg = xf[a:a + TPL_LEN]
        cc = float(tpl @ seg)
        ncc = cc / (np.sqrt(E[a]) + 1e-9)
        if ncc > best[ci]:
            best[ci] = ncc
            best_tpl[ci] = k
print('NCC 计算完成')

# 峰值提取（用候选点序列本身）
kept = []
for i in range(len(CP)):
    if kept and (CP[i] - CP[kept[-1]]) < 0.080:
        if best[i] > best[kept[-1]]:
            kept[-1] = i
    else:
        kept.append(i)
kept = np.array(kept)
mt = CP[kept]
sc = best[kept]
print('NCC 候选 %d 个' % len(mt))

# 评估
def ev(sel_t, tag):
    tp = sum(1 for a in A if len(sel_t) and np.min(np.abs(sel_t - a)) <= 0.30)
    good = sum(1 for t in sel_t if np.min(np.abs(A - t)) <= 0.30)
    print('  %-22s 检出%4d  检测率 %5.1f%%  可信度 %5.1f%%  误报 %4d'
          % (tag, len(sel_t), 100 * tp / len(A),
             100 * good / max(1, len(sel_t)), len(sel_t) - good))
    return tp, good


print()
print('=== NCC 阈值扫描 ===')
for thr in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
    sel = mt[sc >= thr]
    ev(sel, 'NCC>=%.2f' % thr)

# ---------- 远处干扰的时间分布：是不是回声？ ----------
print()
print('=== 远处干扰的时间分布 ===')
z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; is_far = z['is_far']; distA = z['distA']; LEVEL = z['level']
far_t = TP[is_far & (LEVEL > 0.03)]
hist, edges = np.histogram(far_t, bins=17, range=(0, 170))
for i in range(len(hist)):
    print('  %5.0f-%5.0fs  %3d  %s' % (edges[i], edges[i + 1], hist[i], '#' * hist[i]))

# ---------- 回声延迟检验 ----------
print()
print('=== 回声延迟检验：远处干扰相对最近击球的延迟分布 ===')
delays = []
for t in far_t:
    i = int(np.argmin(np.abs(A - t)))
    delays.append(float(t - A[i]))
delays = np.array(delays)
delays = delays[delays > 0]
if len(delays):
    hist, edges = np.histogram(delays, bins=18, range=(0, 3.0))
    for i in range(len(hist)):
        if hist[i]:
            print('  延迟 %4.2f-%4.2fs  %3d  %s' % (edges[i], edges[i + 1], hist[i], '#' * hist[i]))

np.savez('sig/ncc.npz', t=mt, score=sc, tpl=best_tpl[kept])
