# -*- coding: utf-8 -*-
"""验证「去掉第一步的两次去重」值不值：
   第一步的框被删了两层 —— 模型输出后的 NMS 0.5，以及流水线里的 0.45。
   本脚本按原样重跑第一步，但把「被删的框」都留下来，并拿去跑第二步（256）拿骨架，
   再跟同一帧留下来的框比骨架：
     骨架重合 ⇒ 删对了（同一人的重复框）
     骨架差得远 ⇒ 删掉了一个人（这两个门槛误删）
   只读，不改生产。"""
import json, time
import cv2
import numpy as np
from pathlib import Path

import pose_exp as P
import app_server as A

ROOT = Path(__file__).resolve().parent
W, H = P.W, P.H
VID_W, VID_H = P.VID_W, P.VID_H
CROP_EXPAND = P.CROP_EXPAND

D = json.load(open('pose_exp_results.json', encoding='utf-8'))
det = D['det_region']
P.DET = tuple(list(det) + [None] * (3 - len(det)))
DET = P.DET

pose640 = P.YoloPose(ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
pose256 = P.YoloPose(ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')


def infer_raw(model, img):
    """跟 YoloPose.infer 一样，但不做 NMS。"""
    blob, r, dx, dy = P.letterbox(img, model.size)
    out = model.req.infer({0: blob})
    arr = np.asarray(list(out.values())[0])[0].T
    items = []
    for row in arr:
        s = float(row[4])
        if s < P.PERSON_CONF:
            continue
        x, y, w, h = row[:4]
        kp = []
        if len(row) >= 5 + 51:
            for k in range(17):
                kx, ky, kc = row[5 + k * 3:8 + k * 3]
                kp.append([(float(kx) - dx) / r, (float(ky) - dy) / r, float(kc)])
        items.append(([(x - w / 2 - dx) / r, (y - h / 2 - dy) / r,
                       (x + w / 2 - dx) / r, (y + h / 2 - dy) / r], s, kp))
    return items


def crop_rect(b640):
    x0, y0, x1, y1 = b640
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * CROP_EXPAND
    sx = VID_W / W
    X, Y, S = cx * sx, cy * (VID_H / H), side * sx
    a = int(max(0, X - S / 2)); b = int(max(0, Y - S / 2))
    c = int(min(VID_W, X + S / 2)); d = int(min(VID_H, Y + S / 2))
    return a, b, c, d


def skel_stats(a_bbox, a_kp, b):
    kb = b['kpts']
    Hh = max((a_bbox[3] - a_bbox[1]) * 360, (b['bbox'][3] - b['bbox'][1]) * 360)
    sh = 0
    ds = []
    for j in range(17):
        if not (a_kp[j][2] >= 0.4) or not (kb[j][2] >= 0.4):
            continue
        sh += 1
        ds.append(((((a_kp[j][0] - kb[j][0]) * 640) ** 2 +
                    ((a_kp[j][1] - kb[j][1]) * 360) ** 2) ** 0.5) / Hh)
    return (sh, sum(ds) / len(ds) if ds else 9)


cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n_frames = int(round((P.T1 - P.T0) * P.FPS))
print('要处理 %d 帧' % n_frames)

n_raw = n_05 = n_final = 0
del05 = []      # 被模型输出后 NMS 0.5 删掉
del045 = []     # 被流水线 0.45 删掉
t0 = time.time()
for fi in range(n_frames):
    ok, fr = cap.read()
    if not ok:
        break
    small = P.to_640(fr)
    x0 = y0 = 0
    sub = small
    if DET[0]:
        a, b, c, d = [int(v) for v in DET[0]]
        a, b = max(0, a), max(0, b)
        c, d = min(W, c), min(H, d)
        if c - a >= 32 and d - b >= 32:
            sub = small[b:d, a:c].copy()
            x0, y0 = a, b
    if DET[1] is not None and len(DET[1]) >= 3:
        m = np.zeros(sub.shape[:2], np.uint8)
        q = np.round(np.asarray(DET[1], np.float32) - np.float32([x0, y0])).astype(np.int32)
        cv2.fillPoly(m, [q], 255)
        sub[m == 0] = 114

    raw = infer_raw(pose640, sub)
    n_raw += len(raw)
    step05 = P.nms(raw, 0.5)
    n_05 += len(step05)
    keep05 = {id(it) for it in step05}
    for it in raw:
        if id(it) not in keep05:
            del05.append((fi, it, x0, y0))
    # 流水线那一层（0.45），输入是模型输出后的结果
    tri = [(b, s, kp) for b, s, kp in step05]
    final = A._nms_people(tri, 0.45)
    n_final += len(final)
    keepf = {id(it) for it in final}
    for it in tri:
        if id(it) not in keepf:
            del045.append((fi, it, x0, y0))
    if fi % 500 == 0:
        print('  帧 %d/%d  %.1fs  raw %d 保留 %d 删05 %d 删045 %d'
              % (fi, n_frames, time.time() - t0, n_raw, n_final, len(del05), len(del045)))

print('\n模型原始输出 %d 个框 → NMS 0.5 后 %d → 流水线 0.45 后 %d' % (n_raw, n_05, n_final))
print('被 NMS 0.5 删掉 %d 个；被流水线 0.45 再删 %d 个' % (len(del05), len(del045)))

def probe(lst, tag):
    out = []
    for fi, (bb, s, kp), offx, offy in lst:
        wb = [bb[0] + offx, bb[1] + offy, bb[2] + offx, bb[3] + offy]
        a, b, c, d = crop_rect(wb)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if not ok:
            continue
        crop = fr[b:d, a:c]
        if crop.size == 0:
            continue
        its, _ = pose256.infer(crop)
        if not its:
            out.append(dict(f=fi, score=s, kp=None))
            continue
        cw = c - a
        best = max(its, key=lambda z: z[1] - 0.002 * (
            abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
        sx, sy = VID_W / W, VID_H / H
        nb = [(best[0][0] + a) / sx, (best[0][1] + b) / sy,
              (best[0][2] + a) / sx, (best[0][3] + b) / sy]
        kpn = [[(q[0] + a) / VID_W, (q[1] + b) / VID_H, q[2]] for q in best[2]]
        cands = []
        for j, p in enumerate(D['people']['ylp640_256'][fi][1]):
            sh, dev = skel_stats(nb, kpn, p)
            cands.append((sh, dev, j, p['score']))
        cands.sort(key=lambda z: -z[0])
        out.append(dict(f=fi, score=float(best[1]), src_score=float(s), best=cands[0] if cands else None))
    return out

for tag, lst in (('NMS0.5', del05), ('流水线0.45', del045)):
    if not lst:
        print('\n%s：没有删框' % tag)
        continue
    o = probe(lst, tag)
    ok = [r for r in o if r.get('best')]
    dup = [r for r in ok if r['best'][0] >= 6 and r['best'][1] <= 0.05]
    oth = [r for r in ok if not (r['best'][0] >= 6 and r['best'][1] <= 0.05)]
    print('\n%s：删了 %d 个，有骨架可比 %d 个' % (tag, len(lst), len(ok)))
    print('  骨架也重合（删对了）：%d' % len(dup))
    print('  骨架不重合（可能误删一个人）：%d' % len(oth))
    for r in sorted(oth, key=lambda z: z['f'])[:15]:
        sh, dev, j, sc = r['best']
        print('    %6.2fs 被删框分数 %.2f（第一步 %.2f）→ 同帧最近框 #%d 分 %.2f 共同关节 %d 平均差 %.3f'
              % (r['f'] / 30, r['score'], r['src_score'], j, sc, sh, dev))
cap.release()
