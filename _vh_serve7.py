# -*- coding: utf-8 -*-
"""诊断：7.27s 发球为什么没进「击球画面」。
看 6.2~8.6s 的光流/中带动作/分数曲线、局部基线、阈值，以及这一拍在全局的分位。"""
import json
import numpy as np

st = json.load(open('app_state.json', encoding='utf-8'))
K = [k for k in st if k.lower().endswith('annot.mp4')][0]
H = sorted(map(float, st[K]['hits']))
MAN = st[K]['manual']

D = np.load('sig/vh_feats.npz', allow_pickle=True)
A = D['feats'].astype(float)
NM = [str(x) for x in D['names']]
fps = float(D['fps'])
ix = {n: j for j, n in enumerate(NM)}
S = json.load(open('sig/vhit_f1cccc0ae621e979.json', encoding='utf-8'))


def sm(x, s):
    w = max(1, int(s * fps))
    return np.convolve(x, np.ones(w) / w, mode='same')


flow = sm(A[:, ix['flow_max_fmid']], .10)
flow25 = sm(A[:, ix['flow_max_fmid']], .25)
near = sm(A[:, ix['flow_max_nmid']], .25)
far = sm(A[:, ix['flow_max_fmid']], .25)
mid = sm(A[:, ix['m_mid']], .30)
nmid = sm(A[:, ix['m_nmid']], .30)
feet = sm(A[:, ix['m_feet']], .30)
score = sm(A[:, ix['flow_max_fmid']], .25)
lo, hi = np.percentile(score, 50), np.percentile(score, 99.5)
sc = np.clip((score - lo) / (hi - lo), 0, 1)
thr = np.percentile(sc, 90)
print('全局：flow p50 %.2f p90 %.2f p99.5 %.2f  score阈值(p90) %.3f  全局最大 %.2f'
      % (np.percentile(flow25, 50), np.percentile(flow25, 90), np.percentile(flow25, 99.5), thr, flow25.max()))
print('JSON events 0~12s:', [e for e in S['events'] if e[0] <= 12])
print('JSON score 在 6~9s 的最大值:', max(v for t, v in S['score'] if 6 <= t <= 9))

print('\n t     flow  flow25 near  far   mid    nmid   feet  score  备注')
ts = np.arange(6.2, 8.61, 0.1)
marks = {round(h, 1): 'HIT' for h in H if 6 <= h <= 9}
marks[6.6] = 'rally起'
for t in ts:
    i = int(round(t * fps))
    note = marks.get(round(t, 1), '')
    print('%5.2f  %5.2f  %5.2f  %5.2f %5.2f  %6.4f %6.4f %6.4f  %5.3f  %s' %
          (t, flow[i], flow25[i], near[i], far[i], mid[i], nmid[i], feet[i], sc[i], note))

print('\n7.27 这一拍：')
h = 7.27
i = int(h * fps)
for name, arr in (('flow', flow), ('flow25', flow25), ('near', near), ('mid', mid), ('nmid', nmid), ('feet', feet), ('score', sc)):
    seg = arr[int((h - 1.5) * fps):int((h + 0.8) * fps)]
    j = int(np.argmax(seg)) + int((h - 1.5) * fps)
    print('  %-6s 峰 %6.3f 在 %+.2fs  峰值全局分位 p%.0f' %
          (name, arr[j], (j - i) / fps, 100 * np.mean(arr <= arr[j])))

# 局部相对抬升：击球窗口峰值 / 前 3s 基线
print('\n各拍「相对自己前 3s 的抬升倍数」最低的 8 拍：')
rows = []
for h in H:
    a, b = int((h - 1.0) * fps), int((h + 0.5) * fps)
    q0, q1 = int((h - 3.6) * fps), int((h - 0.8) * fps)
    if a < 0 or q1 <= 0:
        continue
    pk = flow25[a:b].max()
    base = np.median(flow25[max(0, q0):max(1, q1)])
    rows.append((pk / (base + 1e-3), h, pk, base))
rows.sort()
for r, h, pk, base in rows[:8]:
    print('  %7.2f  峰 %5.2f 基线 %5.2f  抬升 %.2fx' % (h, pk, base, r))
print('\n同一口径最高的 5 拍：')
for r, h, pk, base in rows[-5:]:
    print('  %7.2f  峰 %5.2f 基线 %5.2f  抬升 %.2fx' % (h, pk, base, r))
