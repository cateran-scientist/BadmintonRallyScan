# -*- coding: utf-8 -*-
"""只读：重读 _tmp_pair640_out.json，把「640 到底改善了没有」掰开看。
不跑推理、不动任何生产文件。
分组依据：第一步两个源框在人工标注里是不是同一个真人。
"""
import json
import math

W, H, FPS = 640, 360, 30
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
names = GT['names']
gts = GT['frames']
P = json.load(open('P:/tracknet/_tmp_pair640_out.json', encoding='utf-8'))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def gt_of(fi):
    if fi < 0 or fi >= len(gts):
        return []
    return [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], d['who'])
            for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]


def who_of(box, fi, thr=0.3):
    g = gt_of(fi)
    if not g:
        return None, 0.0, None
    j = max(range(len(g)), key=lambda k: iou(box, g[k][0]))
    v = iou(box, g[j][0])
    return (names[g[j][1]], v, g[j][0]) if v > thr else (None, v, None)


rows = []
for p in P:
    fi = int(round(p['t'] * FPS))
    w1, v1, g1 = who_of(p['bi'], fi)
    w2, v2, g2 = who_of(p['bj'], fi)
    if w1 is None or w2 is None:
        kind = 'unk'
    elif w1 == w2:
        kind = 'same'
    else:
        kind = 'diff'
    rows.append(dict(p, fi=fi, kind=kind, w1=w1, w2=w2, v1=v1, v2=v2, g1=g1, g2=g2))

from collections import Counter, defaultdict
print('=== 对子类型（按人工标注）===')
print(dict(Counter(r['kind'] for r in rows)))


def stats(v):
    v = sorted(v)
    if not v:
        return 'n=0'
    n = len(v)
    return 'n=%d 中位 %.2f 均值 %.2f 最小 %.2f 最大 %.2f' % (n, v[n // 2], sum(v) / n, v[0], v[-1])


print()
print('=== 一、640 能不能把这两个人分开（每对 640 给出的候选数）===')
for k in ('diff', 'same', 'unk'):
    s = [r for r in rows if r['kind'] == k]
    if not s:
        continue
    print('%-4s 对=%3d  候选数分布 %s  「一对一都配上」%d 对（%.0f%%）'
          % (k, len(s), dict(Counter(r['ncand'] for r in s)),
             sum(1 for r in s if r['nassigned'] == 2), 100.0 * sum(1 for r in s if r['nassigned'] == 2) / len(s)))

print()
print('=== 二、关键点 conf>=0.4 的个数：640 vs 256（每人分别算）===')
for k in ('diff', 'same', 'unk'):
    s = [r for r in rows if r['kind'] == k]
    a = [r['kpok640'][i] for r in s for i in range(len(r['kpok640']))]
    b = [r['kpok256'][i] for r in s for i in range(len(r['kpok256'])) if r['kpok256'][i] >= 0]
    if not a or not b:
        continue
    print('%-4s 640: 均值 %.2f 中位 %d   256: 均值 %.2f 中位 %d   差 %+.2f'
          % (k, sum(a) / len(a), sorted(a)[len(a) // 2], sum(b) / len(b), sorted(b)[len(b) // 2],
             sum(a) / len(a) - sum(b) / len(b)))

# 只在两人不同、且两人都真的被找到的 pair 上，逐人配对比较
d2 = [r for r in rows if r['kind'] == 'diff' and r['nassigned'] == 2
      and all(x >= 0 for x in r['kpok256']) and len(r['kpok640']) == 2]
print()
print('可逐人配对比较的「两个真人」对：%d 对' % len(d2))
better = worse = same = 0
deltas = []
for r in d2:
    for i in (0, 1):
        dd = r['kpok640'][i] - r['kpok256'][i]
        deltas.append(dd)
        if dd > 0:
            better += 1
        elif dd < 0:
            worse += 1
        else:
            same += 1
if deltas:
    print('  逐人（%d 人次）：640 更好 %d / 更差 %d / 持平 %d，差的中位 %.2f，均值 %.2f'
          % (len(deltas), better, worse, same,
             sorted(deltas)[len(deltas) // 2], sum(deltas) / len(deltas)))
else:
    print('  没有可比较的人次')

print()
print('=== 三、被遮住的那个人（框小、被大框包含）关键点是否改善 ===')
occ_b, occ_w, occ_s = [], [], []
for r in d2:
    bi, bj = r['bi'], r['bj']
    ai = (bi[2] - bi[0]) * (bi[3] - bi[1])
    aj = (bj[2] - bj[0]) * (bj[3] - bj[1])
    # 小框 = 被遮的那位
    k = 0 if ai < aj else 1
    dd = r['kpok640'][k] - r['kpok256'][k]
    (occ_s if dd == 0 else occ_b if dd > 0 else occ_w).append(r)
print('  被遮的人：640 更好 %d 人次 / 更差 %d / 持平 %d' % (len(occ_b), len(occ_w), len(occ_s)))
d_occ = []
for r in d2:
    ai = (r['bi'][2] - r['bi'][0]) * (r['bi'][3] - r['bi'][1])
    aj = (r['bj'][2] - r['bj'][0]) * (r['bj'][3] - r['bj'][1])
    k = 0 if ai < aj else 1
    d_occ.append(r['kpok640'][k] - r['kpok256'][k])
if d_occ:
    print('  被遮的人 conf>=0.4 个数差：中位 %+.2f 均值 %+.2f' %
          (sorted(d_occ)[len(d_occ) // 2], sum(d_occ) / len(d_occ)))

print()
print('=== 四、框完整性：640 的框高 vs 人工框高（只在源框对得上人工框时）===')
r640, r256 = [], []
for r in d2:
    for i, (bb, gg, vv) in enumerate(((r['bi'], r['g1'], r['v1']), (r['bj'], r['g2'], r['v2']))):
        if vv is None or gg is None or vv < 0.5:
            continue
        hgt = gg[3] - gg[1]
        if hgt <= 0:
            continue
        r640.append(r['h640'][i] / hgt)
        if r['h256'][i] > 0:
            r256.append(r['h256'][i] / hgt)
for tag, v in (('640', r640), ('256', r256)):
    if v:
        v2 = sorted(v)
        print('  %s 框高 / 人工框高：中位 %.3f  均值 %.3f  |偏差|均值 %.3f  （n=%d）'
              % (tag, v2[len(v2) // 2], sum(v) / len(v),
                 sum(abs(x - 1) for x in v) / len(v), len(v)))

print()
print('=== 五、640 的框与第一步源框的位置关系（改写幅度）===')
allio = [x for r in rows for x in r['iou_src']]
allio.sort()
print('  交并比：中位 %.2f  25%% %.2f  最小 %.2f  <0.5 的占 %.0f%%'
      % (allio[len(allio) // 2], allio[len(allio) // 4], allio[0],
         100.0 * sum(1 for x in allio if x < 0.5) / len(allio)))

print()
print('=== 六、按包含度分层，关键点差（diff 组，逐人）===')
bands = [(0.2, 0.35), (0.35, 0.5), (0.5, 0.7), (0.7, 1.01)]
for lo, hi in bands:
    s = [r for r in d2 if lo <= r['cont'] < hi]
    if not s:
        continue
    d = [r['kpok640'][i] - r['kpok256'][i] for r in s for i in (0, 1)]
    print('  包含度 %.2f~%.2f：%2d 对  640-256 差 均值 %+.2f 中位 %+.2f'
          % (lo, hi, len(s), sum(d) / len(d), sorted(d)[len(d) // 2]))

print()
print('=== 七、那 17 帧（0:26.87~0:27.40）在这份实验里是什么样 ===')
seg = [r for r in rows if 26.85 <= r['t'] <= 27.42]
print('  落在该时段的对：%d 对' % len(seg))
for r in seg[:20]:
    print('   %.2fs cont=%.2f 两边=%s/%s  ncand=%d 配上=%d  kp640=%s kp256=%s'
          % (r['t'], r['cont'], r['w1'], r['w2'], r['ncand'], r['nassigned'],
             r['kpok640'], r['kpok256']))
