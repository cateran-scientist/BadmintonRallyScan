"""聚焦：把候选按「响度」分层，看强事件里还剩多少真干扰。

用户目标（前170s，排除发球）：
  检测率 >99%（45 拍里命中 ≥44）
  可信度 >99%（报出的事件里假的不超过 1%）
→ 实际上要求「几乎零误报」。

所以必须先弄清：在这段干净音频里，到底有多少「响但不是击球」的事件？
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

w = np.load('sig/wavefeat.npz')
TT, TP = w['t'], w['tp']
DEC, DUR, SHP, ATK, PKV, BODY = w['decay'], w['dur'], w['sharp'], w['attack'], w['peakv'], w['body']

# 距最近可闻击球的距离
dist = np.array([np.min(np.abs(A - t)) if len(A) else 9.9 for t in TT])
# 距最近球落的距离
dl = np.array([np.min(np.abs(L - t)) if len(L) else 9.9 for t in TT])

print('=== 按「响度(峰值电平)」分层 ===')
print('  峰值>   总候选  击球本体  远处干扰(>1.2s)  球落附近  紧邻击球')
for thr in (0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3):
    m = PKV > thr
    far = int((m & (dist > 1.2)).sum())
    land = int((m & (dl <= 0.4) & (dist > 1.2)).sum())
    near = int((m & (dist <= 0.4)).sum())
    print('  %.2f   %5d   %3d      %4d            %3d        %4d'
          % (thr, int(m.sum()), int((m & BODY).sum()), far, land, near))

print()
print('=== 响事件（峰值>0.08）逐个看：是什么 ===')
strong = np.flatnonzero(PKV > 0.08)
print('  共 %d 个' % len(strong))
far_strong = [i for i in strong if dist[i] > 1.2]
print('  其中远处（>1.2s 无击球）%d 个 —— 这些是确定误报' % len(far_strong))
for i in far_strong[:40]:
    print('    t=%7.2f  峰值%.3f 衰减%5.1fms 持续%6.1fms 峰前后%5.2f 距球落%.1fs'
          % (TT[i], PKV[i], DEC[i], DUR[i], SHP[i], dl[i]))

print()
print('=== 击球本体 vs 远处强干扰 的波形特征对比 ===')
far_mask = (dist > 1.2) & (PKV > 0.05)
if far_mask.sum() >= 5:
    for name, v in (('峰值电平', PKV), ('衰减ms', DEC), ('持续ms', DUR), ('峰前后比', SHP)):
        print('  %-8s 击球本体中位 %8.3f   远处强干扰中位 %8.3f'
              % (name, np.median(v[BODY]), np.median(v[far_mask])))
