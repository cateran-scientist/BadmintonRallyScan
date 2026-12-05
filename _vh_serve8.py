# -*- coding: utf-8 -*-
"""验证：7s 发球漏检是不是「绝对速度低」造成的；短基线相对抬升能不能补上。
只读特征文件，不改生产脚本。"""
import json
import numpy as np

st = json.load(open('app_state.json', encoding='utf-8'))
K = [k for k in st if k.lower().endswith('annot.mp4')][0]
H = np.array(sorted(map(float, st[K]['hits'])))

D = np.load('sig/vh_feats.npz', allow_pickle=True)
A = D['feats'].astype(float)
NM = [str(x) for x in D['names']]
fps = float(D['fps'])
N = len(A)
ix = {n: j for j, n in enumerate(NM)}


def sm(x, s):
    w = max(1, int(s * fps))
    return np.convolve(x, np.ones(w) / w, mode='same')


flow = sm(A[:, ix['flow_max_fmid']], .25)
nmid = sm(A[:, ix['m_nmid']], .30)

# 短基线：t 前 1.5~0.5s 的中位数（不用 3s，避免把「走进站位」算成基线）
base = np.zeros(N)
base_m = np.zeros(N)
for i in range(N):
    a, b = max(0, i - int(1.5 * fps)), max(1, i - int(0.5 * fps))
    base[i] = np.median(flow[a:b]) if b > a else flow[i]
    base_m[i] = np.median(nmid[a:b]) if b > a else nmid[i]
rel = flow / (base + 0.25)
rel_m = nmid / (base_m + 0.0015)


def peaks(sc, mask, min_gap=0.6):
    cand = np.where(mask)[0]
    if not len(cand):
        return np.array([])
    out = [cand[0]]
    for i in cand[1:]:
        if (i - out[-1]) / fps >= min_gap:
            out.append(i)
        elif sc[i] > sc[out[-1]]:
            out[-1] = i
    return np.array(out)


def report(name, sc, thr, base_max=0.7):
    m = (sc >= thr) & (base < base_max)
    pk = peaks(sc, m) / fps
    pk = pk[pk <= 175]
    used, det, miss = set(), 0, []
    for h in H:
        if not len(pk):
            miss.append(h)
            continue
        j = int(np.argmin(np.abs(pk - h)))
        if abs(pk[j] - h) <= .5 and j not in used:
            used.add(j); det += 1
        else:
            miss.append(h)
    fp = [pk[j] for j in range(len(pk)) if j not in used]
    print('%-22s thr %.1f  检出 %2d/%d  点 %2d  可信 %.0f%%  7.27:%s' %
          (name, thr, det, len(H), len(pk), 100 * det / max(1, len(pk)),
           '有' if any(abs(p - 7.27) <= .5 for p in pk) else '无'))
    print('    漏：' + ' '.join('%.1f' % x for x in miss[:20]))
    print('    误：' + ' '.join('%.1f' % x for x in fp[:20]))
    return pk


# 先看 7.27 附近相对量的实际数值
print('7.27 前后：t  flow  base  rel   nmid  base_m rel_m')
for t in np.arange(6.6, 8.01, 0.1):
    i = int(round(t * fps))
    print('%5.2f  %5.2f %5.2f %5.2f  %6.4f %6.4f %5.2f%s' %
          (t, flow[i], base[i], rel[i], nmid[i], base_m[i], rel_m[i],
           '  <HIT' if abs(t - 7.27) < .06 or abs(t - 7.93) < .06 else ''))

print('\n=== 只用「挥拍相对抬升」 rel ===')
for thr in (1.6, 1.9, 2.2, 2.6):
    report('rel', rel, thr)
print('\n=== 只用「中带相对抬升」 rel_m ===')
for thr in (2.2, 2.8, 3.4):
    report('rel_m', rel_m, thr)
print('\n=== rel 与 rel_m 同时满足 ===')
for a, b in ((1.6, 2.0), (1.9, 2.4), (2.2, 2.8)):
    m = (rel >= a) & (rel_m >= b) & (base < 0.7)
    pk = peaks(rel, m) / fps
    pk = pk[pk <= 175]
    used, det, miss = set(), 0, []
    for h in H:
        j = int(np.argmin(np.abs(pk - h))) if len(pk) else -1
        if j >= 0 and abs(pk[j] - h) <= .5 and j not in used:
            used.add(j); det += 1
        else:
            miss.append(h)
    fp = [pk[j] for j in range(len(pk)) if j not in used]
    print('rel>=%.1f rel_m>=%.1f  检出 %2d/%d 点 %2d 可信 %.0f%% 7.27:%s' %
          (a, b, det, len(H), len(pk), 100 * det / max(1, len(pk)),
           '有' if any(abs(p - 7.27) <= .5 for p in pk) else '无'))
    print('    误：' + ' '.join('%.1f' % x for x in fp[:20]))
