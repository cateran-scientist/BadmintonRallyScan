"""横带开/关 A/B：第一步（整幅 + 3 条竖带）去掉竖带之后，少检 / 多检出多少。

口径（写清，别混）：
  · 基准 = 现状（bands=True，整幅 1 次 + 3 条竖带）。新方案 = bands=False（只整幅 1 次）。
  · 检测率 = 基准里的框，有多大比例在新方案里也检到了（框重合度 ≥0.5，一对一）。
  · 多检出 = 新方案里比基准多出来的框（同帧）。
  · 远区 = 640 口径框高 <108 px（任务书 §3.3 的兜底阈值，只用来分档，不当判据）。
  · 只跑 0:00–0:10（300 帧），不碰 8766、不写任何状态文件。
"""
import json
import sys
import time

import cv2

import pose_exp as P
import app_server as A

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(base, new, thr=0.5):
    """一对一贪心配对，返回（配上基准数, 多出数, 配上的框重合度列表）。"""
    cand = sorted(((iou(b['bbox'], n['bbox']), i, j)
                   for i, b in enumerate(base) for j, n in enumerate(new)), reverse=True)
    ub, un, ok = set(), set(), []
    for u, i, j in cand:
        if u < thr or i in ub or j in un:
            continue
        ub.add(i)
        un.add(j)
        ok.append(u)
    return len(ub), len(new) - len(un), ok


frames, dec_ms = P.stage1_reader(P.VIDEO, 640)
frames = frames[:N]
print('帧数', len(frames), '解码 %.1f ms/帧' % dec_ms,
      '| 球场标定', bool(P.COURT), '| 裁切区', P.DET[0])

smalls = [P.to_640(fr) for fr in frames]
kw = dict(crop=P.DET[0], poly=P.DET[1], ground=P.DET[2])

for _ in range(5):          # 预热
    A._detect_people_img(smalls[0], None, 0.0, bands=True, **kw)
    A._detect_people_img(smalls[0], None, 0.0, bands=False, **kw)

res = {'on': [], 'off': []}
ms = {'on': 0.0, 'off': 0.0}
diff_frames = []
for k, sm in enumerate(smalls):
    t = P.T0 + k / P.FPS
    t0 = time.perf_counter()
    ron = A._detect_people_img(sm, None, t, bands=True, **kw)
    ms['on'] += (time.perf_counter() - t0) * 1000
    t0 = time.perf_counter()
    roff = A._detect_people_img(sm, None, t, bands=False, **kw)
    ms['off'] += (time.perf_counter() - t0) * 1000
    res['on'].append(ron['people'])
    res['off'].append(roff['people'])
    nb, extra, _ = match(ron['people'], roff['people'])
    if nb < len(ron['people']) or extra > 0:
        diff_frames.append((t, len(ron['people']), len(roff['people']), nb, extra))

n = len(smalls)
n_on = sum(len(v) for v in res['on'])
n_off = sum(len(v) for v in res['off'])
print('\n人数/帧：现状 %.2f   去竖带 %.2f' % (n_on / n, n_off / n))

tot_b = tot_hit = tot_extra = 0
far_b = far_hit = 0
far_extra = 0
ious = []
for i in range(n):
    b, h = res['on'][i], res['off'][i]
    nb, extra, ok = match(b, h)
    tot_b += len(b)
    tot_hit += nb
    tot_extra += extra
    ious += ok
    # 远区单独记：基准里的远区框漏了几个、新方案多出的远区框几个
    # （按框高 640 口径 <108 px，或在新方案里完全没有对应框）
    matched = set()
    cand = sorted(((iou(p['bbox'], q['bbox']), x, y)
                   for x, p in enumerate(b) for y, q in enumerate(h)), reverse=True)
    for u, x, y in cand:
        if u < 0.5 or x in matched:
            continue
        matched.add(x)
    for x, p in enumerate(b):
        hpx = (p['bbox'][3] - p['bbox'][1]) * 360
        if hpx < 108:
            far_b += 1
            if x in matched:
                far_hit += 1
    for y, q in enumerate(h):
        hpx = (q['bbox'][3] - q['bbox'][1]) * 360
        best = max((iou(p['bbox'], q['bbox']) for p in b), default=0.0)
        if hpx < 108 and best < 0.5:
            far_extra += 1

print('检测率（现状的框，去竖带后还检到的）：%d/%d = %.1f%%'
      % (tot_hit, tot_b, tot_hit / max(1, tot_b) * 100))
print('多检出（去竖带多出来的框）：%d 个（%.3f 个/帧）' % (tot_extra, tot_extra / n))
print('  配上框的重合度：中位 %.3f  p10 %.3f  p1 %.3f'
      % (sorted(ious)[len(ious) // 2] if ious else 0,
         sorted(ious)[int(len(ious) * 0.10)] if ious else 0,
         sorted(ious)[int(len(ious) * 0.01)] if ious else 0))
print('远区（框高 <108 px，640 口径）：现状 %d 个框，其中去竖带后漏掉 %d 个（漏检率 %.1f%%）；'
      '去竖带多出来的远区框 %d 个'
      % (far_b, far_b - far_hit, (far_b - far_hit) / max(1, far_b) * 100, far_extra))
print('耗时：现状 %.1f ms/帧   去竖带 %.1f ms/帧（省 %.0f%%）'
      % (ms['on'] / n, ms['off'] / n, (1 - ms['off'] / max(1e-9, ms['on'])) * 100))
print('\n有差别的帧 %d / %d，前 12 个（时刻 现状数 去竖带数 配上 多出）：' % (len(diff_frames), n))
for d in diff_frames[:12]:
    print('  %.2fs  %d  %d  配上 %d  多出 %d' % d)

# ---- 重复框：同帧一个框被另一个框吃掉 ≥60%（任务书 §16.2 的指纹）----
def dup_flags(boxes, thr=0.6):
    out = []
    for i, p in enumerate(boxes):
        a = p['bbox']
        area = (a[2] - a[0]) * (a[3] - a[1])
        best = 0.0
        for j, q in enumerate(boxes):
            if i == j:
                continue
            bb = q['bbox']
            ix = max(0.0, min(a[2], bb[2]) - max(a[0], bb[0]))
            iy = max(0.0, min(a[3], bb[3]) - max(a[1], bb[1]))
            if ix <= 0 or iy <= 0 or area <= 0:
                continue
            best = max(best, ix * iy / area)
        out.append(best >= thr)
    return out


dup_on = dup_off = 0
missed = 0
missed_dup = 0
for i in range(n):
    b, h = res['on'][i], res['off'][i]
    don = dup_flags(b)
    doff = dup_flags(h)
    dup_on += sum(don)
    dup_off += sum(doff)
    # 被漏掉的基准框里，有多少本身就是重复框
    cand = sorted(((iou(p['bbox'], q['bbox']), x, y)
                   for x, p in enumerate(b) for y, q in enumerate(h)), reverse=True)
    hit = set()
    for u, x, y in cand:
        if u < 0.5 or x in hit:
            continue
        hit.add(x)
    for x, p in enumerate(b):
        if x not in hit:
            missed += 1
            if don[x]:
                missed_dup += 1
print('\n重复框（同帧被别的框吃掉 ≥60%%）：现状 %d 个（%.2f/帧）  去竖带 %d 个（%.2f/帧）'
      % (dup_on, dup_on / n, dup_off, dup_off / n))
print('去竖带漏掉的 %d 个框里，有 %d 个（%.0f%%）在现状里本来就是重复框 —— '
      '也就是真少检的只有 %d 个'
      % (missed, missed_dup, missed_dup / max(1, missed) * 100, missed - missed_dup))

# 那批「真少检」的框长什么样：框高 / 分数 / 是否远区
real = []
for i in range(n):
    b, h = res['on'][i], res['off'][i]
    don = dup_flags(b)
    cand = sorted(((iou(p['bbox'], q['bbox']), x, y)
                   for x, p in enumerate(b) for y, q in enumerate(h)), reverse=True)
    hit = set()
    for u, x, y in cand:
        if u < 0.5 or x in hit:
            continue
        hit.add(x)
    for x, p in enumerate(b):
        if x in hit or don[x]:
            continue
        hpx = (p['bbox'][3] - p['bbox'][1]) * 360
        best = max((iou(p['bbox'], q['bbox']) for q in h), default=0.0)
        real.append((hpx, p['score'], best))
if real:
    hs = sorted(r[0] for r in real)
    ss = sorted(r[1] for r in real)
    print('  这 %d 个框：框高中位 %.0f px（640 口径，最小 %.0f / 最大 %.0f）；'
          '分数中位 %.2f；框高 <108 px 的占 %.0f%%；与去竖带结果最好重合度中位 %.2f'
          % (len(real), hs[len(hs) // 2], hs[0], hs[-1], ss[len(ss) // 2],
             sum(1 for r in real if r[0] < 108) / len(real) * 100,
             sorted(r[2] for r in real)[len(real) // 2]))

# ---- 换判据复核：同一个人的判法会影响「漏多少」，必须给敏感性 ----
def match_center(base, new, k=0.5):
    """按框中心距 <k×框高 判同一个人（对框形差不敏感），一对一贪心。"""
    cand = []
    for i, p in enumerate(base):
        a = p['bbox']
        hh = (a[3] - a[1]) * 360
        ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
        for j, q in enumerate(new):
            b = q['bbox']
            bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            d = (((ax - bx) * 640) ** 2 + ((ay - by) * 360) ** 2) ** 0.5
            cand.append((d / max(1e-6, hh * k), i, j))
    cand.sort()
    ub, un = set(), set()
    for r, i, j in cand:
        if r > 1 or i in ub or j in un:
            continue
        ub.add(i)
        un.add(j)
    return len(ub), len(new) - len(un)


for thr in (0.5, 0.3):
    b_ = h_ = e_ = 0
    for i in range(n):
        a, c, _u = match(res['on'][i], res['off'][i], thr)
        b_ += a
        e_ += c
    print('按框重合度 ≥%.1f 判同一个人：检测率 %d/%d = %.1f%%'
          % (thr, b_, tot_b, b_ / max(1, tot_b) * 100))
b_ = e_ = 0
for i in range(n):
    a, c = match_center(res['on'][i], res['off'][i])
    b_ += a
    e_ += c
print('按「框中心距 < 半个框高」判同一个人：检测率 %d/%d = %.1f%%'
      % (b_, tot_b, b_ / max(1, tot_b) * 100))

