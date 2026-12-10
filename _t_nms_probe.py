# -*- coding: utf-8 -*-
"""验证「第二步去重该不该用交并比」：
   现算法在第二步精修后用交并比 0.5 删掉了 147 个框。把那 147 个框的骨架重新算出来
   （重新裁图跑一次 256 模型），再跟同一帧留下的框比骨架 ——
   骨架也重合 ⇒ 删对了（同一人的重复框）；骨架差得远 ⇒ 误删了一个人（交并比这把尺子的错）。
   只读，不改生产。"""
import json, time
import cv2
import numpy as np
from pathlib import Path

import pose_exp as P
import app_server as A

ROOT = Path(__file__).resolve().parent
VID_W, VID_H = P.VID_W, P.VID_H
W, H = P.W, P.H
CROP_EXPAND = P.CROP_EXPAND

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
det = D['det_region']
P.DET = tuple(list(det) + [None] * (3 - len(det)))
rows = D['people']['ylp640_256']
drops = D['dropped']['ylp640_256']

targets = []
for t, items in drops:
    for it in items:
        if it['reason'] == 'nms':
            targets.append((t, it))
print('第二步被交并比删掉的框：%d 个，涉及 %d 帧'
      % (len(targets), len({round(t * 30) for t, _ in targets})))

pose256 = P.YoloPose(ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')


def crop_of(b640):
    x0, y0, x1, y1 = b640
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * CROP_EXPAND
    sx = VID_W / W
    X, Y, S = cx * sx, cy * (VID_H / H), side * sx
    a = int(max(0, X - S / 2)); b = int(max(0, Y - S / 2))
    c = int(min(VID_W, X + S / 2)); d = int(min(VID_H, Y + S / 2))
    return a, b, c, d


def skel_stats(a, b):
    ka, kb = a['kpts'], b['kpts']
    Hh = max((a['bbox'][3] - a['bbox'][1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    sh = 0
    ds = []
    for j in range(17):
        if not (ka[j][2] >= 0.4) or not (kb[j][2] >= 0.4):
            continue
        sh += 1
        ds.append(((((ka[j][0] - kb[j][0]) * 640) ** 2 +
                    ((ka[j][1] - kb[j][1]) * 360) ** 2) ** 0.5) / Hh)
    return (sh, sum(ds) / len(ds) if ds else 9)


def contain(a, b):
    ar = lambda z: max(0, z[2] - z[0]) * max(0, z[3] - z[1])
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    it = ix * iy
    return it / min(ar(a), ar(b)) if it > 0 else 0


cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
cache = {'f': None, 'fr': None}
out = []
t0 = time.time()
for n, (t, it) in enumerate(sorted(targets, key=lambda z: z[0]), 1):
    f = int(round(t * 30))
    if cache['f'] != f:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, fr = cap.read()
        if not ok:
            print('读不到帧', f); continue
        cache = {'f': f, 'fr': fr}
    fr = cache['fr']
    b = [it['bbox'][0] * W, it['bbox'][1] * H, it['bbox'][2] * W, it['bbox'][3] * H]
    x0, y0, x1, y1 = crop_of(b)
    crop = fr[y0:y1, x0:x1]
    if crop.size == 0:
        continue
    its, _ = pose256.infer(crop)
    if not its:
        out.append(dict(f=f, t=t, src=it.get('src'), kp=None, note='第二步在这张裁图里没找到人'))
        continue
    cw = x1 - x0
    best = max(its, key=lambda z: z[1] - 0.002 * (
        abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
    sx, sy = VID_W / W, VID_H / H
    nb = [(best[0][0] + x0) / sx, (best[0][1] + y0) / sy,
          (best[0][2] + x0) / sx, (best[0][3] + y0) / sy]
    kp = [[(q[0] + x0) / VID_W, (q[1] + y0) / VID_H, q[2]] for q in best[2]]
    rec = dict(f=f, t=t, src=it.get('src'), bbox=nb, kpts=kp, score=float(best[1]))
    # 与同帧留下的框比
    cands = []
    for j, p in enumerate(rows[f][1]):
        sh, dev = skel_stats(rec, p)
        cands.append((sh, dev, j, p['score'], contain(rec['bbox'], p['bbox']),
                      abs(rec['bbox'][1] - p['bbox'][1]) * 360))
    cands.sort(key=lambda z: -z[0])
    rec['best'] = cands[0] if cands else None
    out.append(rec)
    if n % 20 == 0:
        print('  %d/%d  %.1fs' % (n, len(targets), time.time() - t0))
cap.release()

json.dump([{k: v for k, v in r.items() if k != 'kpts'} for r in out],
          open('_t_nms_probe.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)

ok = [r for r in out if r.get('best')]
print('\n有骨架可比的 %d / %d 个（其余是第二步在裁图里没找到人）' % (len(ok), len(out)))
dup = [r for r in ok if r['best'][0] >= 6 and r['best'][1] <= 0.05]
other = [r for r in ok if not (r['best'][0] >= 6 and r['best'][1] <= 0.05)]
print('  骨架也重合（删对了）：%d' % len(dup))
print('  骨架不重合（可能误删了一个人）：%d' % len(other))
print('\n骨架不重合的那些：')
for r in sorted(other, key=lambda z: z['f']):
    sh, dev, j, sc, cont, topd = r['best']
    print('  %6.2fs 被删框分数 %.2f / 同帧最近框 #%d 分 %.2f：共同关节 %d 平均差 %.3f 包含度 %.2f 顶差 %.1f'
          % (r['t'], r['score'], j, sc, sh, dev, cont, topd))
