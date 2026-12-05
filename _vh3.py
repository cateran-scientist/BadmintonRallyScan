# -*- coding: utf-8 -*-
"""击球画面 第 3 轮：评估 30fps 特征与 51 个人标击球的相关性（事件级）。
只读 sig/vh_feats.npz，不改生产代码。"""
import json
import numpy as np

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
V = st[KEY]
H = np.array(sorted(map(float, V['hits'])))
MAN = V['manual']

D = np.load('sig/vh_feats.npz', allow_pickle=True)
F = D['feats'].astype(np.float64)
NAMES = [str(x) for x in D['names']]
FPS = float(D['fps'])
N = len(F)
T = N / FPS
print('特征 %s  %d 帧 %.1fs' % (F.shape, N, T))


def smooth(x, sec):
    w = max(1, int(sec * FPS))
    k = np.ones(w) / w
    return np.convolve(x, k, mode='same')


def auc(pos, neg):
    x = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(x)).astype(float) + 1
    n1 = len(pos)
    return (r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * len(neg))


POSW = (-0.60, 0.30)
POS = np.zeros(N, bool)
for h in H:
    POS[max(0, int((h + POSW[0]) * FPS)):min(N, int((h + POSW[1]) * FPS) + 1)] = True
NEG = np.ones(N, bool)
for h in H:
    NEG[max(0, int((h - 1.6) * FPS)):min(N, int((h + 1.6) * FPS))] = False
rng = np.random.default_rng(5)
neg_idx = rng.choice(np.where(NEG)[0], min(4000, NEG.sum()), replace=False)

print('\n== 帧级 AUC（击球前0.6s~后0.3s vs 随机帧；>0.5 越大越像击球）==')
cache = {}
for j, n in enumerate(NAMES):
    v = smooth(F[:, j], 0.10)
    cache[n] = v
    print('  %-15s %.3f' % (n, auc(v[POS], v[neg_idx])))


def peaks(score, thr, min_gap=0.5):
    cand = np.where(score >= thr)[0]
    if not len(cand):
        return np.array([])
    out = [cand[0]]
    for i in cand[1:]:
        if (i - out[-1]) / FPS >= min_gap:
            out.append(i)
        elif score[i] > score[out[-1]]:
            out[-1] = i
    return np.array(out)


def eval_events(score, thr, min_gap=0.5, tol=0.5):
    pk = peaks(score, thr, min_gap)
    pt = pk / FPS
    pt = pt[pt <= 175]
    used = []
    det = 0
    for h in H:
        if not len(pt):
            break
        j = int(np.argmin(np.abs(pt - h)))
        if abs(pt[j] - h) <= tol and j not in used:
            used.append(j)
            det += 1
    fp = len(pt) - len(used)
    return det, len(pt), fp


print('\n== 单特征事件级（0~175s，±0.5s，峰间隔>=0.5s，平滑0.10s）==')
for name in sorted(cache, key=lambda n: -auc(cache[n][POS], cache[n][neg_idx]))[:8]:
    s = cache[name]
    print('--', name)
    for q in (70, 80, 90, 95, 98):
        det, n, fp = eval_events(s, np.percentile(s, q))
        print('   p%-2d 检出 %2d/%d  点 %3d  误 %3d  (精度 %.0f%%)' %
              (q, det, len(H), n, fp, 100 * det / max(1, n)))

# ---------- 复合分：中带动作 - 脚步 + 集中度，取 z ----------
def z(x):
    return (x - np.median(x)) / (np.percentile(x, 75) - np.percentile(x, 25) + 1e-9)


combos = {
    'z(nmid)+z(strong)-z(feet)': z(cache['m_nmid']) + z(cache['strong_mid']) - 0.5 * z(cache['m_feet']),
    'z(nmid)+z(conc3)': z(cache['m_nmid']) + 0.5 * z(cache['conc3']),
    'z(cellmax)*conc': z(cache['cellmax']) + z(cache['conc3']),
    'z(strong_mid)': z(cache['strong_mid']),
}
print('\n== 复合分 ==')
for name, s in combos.items():
    s = smooth(s, 0.10)
    print('--', name, ' AUC %.3f' % auc(s[POS], s[neg_idx]))
    for q in (80, 90, 95):
        det, n, fp = eval_events(s, np.percentile(s, q))
        print('   p%-2d 检出 %2d/%d  点 %3d  误 %3d  (精度 %.0f%%)' %
              (q, det, len(H), n, fp, 100 * det / max(1, n)))

# ---------- 时间偏移 ----------
print('\n== 每个击球最近的事件峰偏移（用 z(nmid)+z(strong)-z(feet)）==')
s = smooth(combos['z(nmid)+z(strong)-z(feet)'], 0.10)
pk = peaks(s, np.percentile(s, 85)) / FPS
offs = []
for h in H:
    if len(pk):
        j = int(np.argmin(np.abs(pk - h)))
        if abs(pk[j] - h) <= 1.5:
            offs.append(pk[j] - h)
offs = np.array(offs)
if len(offs):
    print('  n=%d 中位 %+.2fs p10 %+.2f p90 %+.2f' %
          (len(offs), np.median(offs), np.percentile(offs, 10), np.percentile(offs, 90)))

# ---------- 发球：安静→动 ----------
starts = np.array([a for a, b in MAN])
is_serve = np.array([len(starts) and np.min(np.abs(starts - h)) <= 0.8 for h in H])
print('\n== 发球（人标回合起点，匹配 %d 拍）== ' % is_serve.sum())
E = smooth(F[:, 0] + F[:, 1], 0.5)   # 中带运动
for name, sel in (('发球', is_serve), ('其他', ~is_serve)):
    if not sel.sum():
        continue
    pre = []
    for h in H[sel]:
        a, b = int((h - 3.2) * FPS), int((h - 0.5) * FPS)
        if a >= 0:
            pre.append(E[a:b].mean())
    print('  %s n=%d 前3秒平均 %.5f（p25 %.5f p75 %.5f）' %
          (name, sel.sum(), np.median(pre), np.percentile(pre, 25), np.percentile(pre, 75)))
