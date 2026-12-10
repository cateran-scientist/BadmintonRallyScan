# -*- coding: utf-8 -*-
"""第一步那两层去重（模型后 NMS 0.5 + 流水线 0.45）到底删掉了什么？

用户的问题：去掉「第一步出框后这一层」、所有第一步框都送第二步精修，会不会更好？

判断标准只有一条：**被删掉的框，是不是真的人**。
  - 骨架与同帧某个留下来的框重合 ⇒ 同一个人的重复框 ⇒ 删对了
  - 骨架差得远（或那一带压根没有别人）⇒ 删掉了一个人 ⇒ 误删

★ 跟上一版（_t_stage1_nms.py）的区别：
  1. 帧还在内存里就立刻把被删框送去第二步精修，**不回头重新定位画面**
     （上一版每个框都要 seek 一次，慢在解码上，35 分钟没跑完）
  2. 只抽一部分帧（每 SKIP 帧取一帧），问题要的是「比例」，不需要逐帧
  3. 边跑边写 JSONL，随时能看到进度
"""
import json, os, time, sys
import cv2
import numpy as np
from pathlib import Path

import pose_exp as P
import app_server as A

ROOT = Path(__file__).resolve().parent
W, H = P.W, P.H
VID_W, VID_H = P.VID_W, P.VID_H
CROP_EXPAND = P.CROP_EXPAND
VAR = 'ylp640_256'

SKIP = int(sys.argv[1]) if len(sys.argv) > 1 else 6      # 每 SKIP 帧取一帧
OUT = '_t_stage1_nms2.jsonl'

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


def skel_stats(ab, akp, p):
    kb = p['kpts']
    Hh = max((ab[3] - ab[1]) * 360, (p['bbox'][3] - p['bbox'][1]) * 360)
    sh = 0
    ds = []
    for j in range(17):
        if not (akp[j][2] >= 0.4) or not (kb[j][2] >= 0.4):
            continue
        sh += 1
        ds.append(((((akp[j][0] - kb[j][0]) * 640) ** 2 +
                    ((akp[j][1] - kb[j][1]) * 360) ** 2) ** 0.5) / Hh)
    return (sh, sum(ds) / len(ds) if ds else 9)


def refine_and_compare(fr, bb640, cand):
    """把被删的框送第二步精修，再跟同帧留下来的框比骨架。"""
    a, b, c, d = crop_rect(bb640)
    if c - a < 8 or d - b < 8:
        return None
    crop = fr[b:d, a:c]
    if crop.size == 0:
        return None
    its, _ = pose256.infer(crop)
    if not its:
        return dict(refined=None)
    cw = c - a
    best = max(its, key=lambda z: z[1] - 0.002 * (
        abs((z[0][0] + z[0][2]) / 2 - cw / 2) + abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
    sx, sy = VID_W / W, VID_H / H
    nb = [(best[0][0] + a) / sx, (best[0][1] + b) / sy,
          (best[0][2] + a) / sx, (best[0][3] + b) / sy]
    kpn = [[(q[0] + a) / VID_W, (q[1] + b) / VID_H, q[2]] for q in best[2]]
    rows = []
    for j, p in enumerate(cand):
        sh, dev = skel_stats(nb, kpn, p)
        rows.append((sh, dev, j, p['score']))
    rows.sort(key=lambda z: -z[0])
    return dict(refined=nb, score=float(best[1]), best=rows[0] if rows else None)


cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
n_frames = int(round((P.T1 - P.T0) * P.FPS))
print('总帧 %d，每 %d 帧取一帧 ⇒ 约 %d 帧要跑' % (n_frames, SKIP, n_frames // SKIP), flush=True)

fo = open(OUT, 'w', encoding='utf-8')
n_raw = n_kept = n_d05 = n_d045 = 0
t0 = time.time()
done = 0
for fi in range(n_frames):
    ok, fr = cap.read()
    if not ok:
        break
    if fi % SKIP:
        continue
    small = P.to_640(fr)
    x0 = y0 = 0
    sub = small
    if DET[0]:
        a0, b0, c0, d0 = [int(v) for v in DET[0]]
        a0, b0 = max(0, a0), max(0, b0)
        c0, d0 = min(W, c0), min(H, d0)
        if c0 - a0 >= 32 and d0 - b0 >= 32:
            sub = small[b0:d0, a0:c0].copy()
            x0, y0 = a0, b0
    if DET[1] is not None and len(DET[1]) >= 3:
        m = np.zeros(sub.shape[:2], np.uint8)
        q = np.round(np.asarray(DET[1], np.float32) - np.float32([x0, y0])).astype(np.int32)
        cv2.fillPoly(m, [q], 255)
        sub[m == 0] = 114

    raw = infer_raw(pose640, sub)
    n_raw += len(raw)
    step05 = P.nms(raw, 0.5)
    keep05 = {id(it) for it in step05}
    tri = [(bb, s, kp) for bb, s, kp in step05]
    final = A._nms_people(tri, 0.45)
    keepf = {id(it) for it in final}
    n_kept += len(final)

    del05 = [(it[0], it[1]) for it in raw if id(it) not in keep05]
    del045 = [(it[0], it[1]) for it in step05 if id(it) not in keepf]
    n_d05 += len(del05)
    n_d045 += len(del045)

    cand = D['people'][VAR][fi][1] if fi < len(D['people'][VAR]) else []
    for layer, lst in (('NMS0.5', del05), ('流水线0.45', del045)):
        for bb, s in lst:
            wb = [bb[0] + x0, bb[1] + y0, bb[2] + x0, bb[3] + y0]
            r = refine_and_compare(fr, wb, cand)
            rec = dict(f=fi, layer=layer, src_score=round(float(s), 4),
                       bbox=[round(float(v), 5) for v in wb])
            if r is None:
                rec['verdict'] = 'crop_too_small'
            elif r['refined'] is None:
                rec['verdict'] = 'no_person'
            else:
                sh, dev, j, sc = r['best'] if r['best'] else (0, 9, -1, None)
                rec.update(rscore=round(r['score'], 4), shared=sh, dev=round(float(dev), 4),
                           near_idx=j, near_score=sc,
                           verdict=('dup' if (sh >= 4 and dev <= 0.06) else 'other'))
            fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
            fo.flush()
    done += 1
    if done % 50 == 0:
        print('  已跑 %d 帧  %.0fs  raw %d 留下 %d 删05 %d 删045 %d'
              % (done, time.time() - t0, n_raw, n_kept, n_d05, n_d045), flush=True)

fo.close()
cap.release()
print('\n模型原始输出 %d 个框 → NMS 0.5 后 %d → 流水线 0.45 后 %d'
      % (n_raw, n_raw - n_d05, n_kept), flush=True)
print('被 NMS 0.5 删掉 %d 个；被流水线 0.45 再删 %d 个' % (n_d05, n_d045), flush=True)

recs = [json.loads(l) for l in open(OUT, encoding='utf-8')]
for layer in ('NMS0.5', '流水线0.45'):
    sub = [r for r in recs if r['layer'] == layer]
    if not sub:
        print('\n%s：没有删框' % layer); continue
    dup = [r for r in sub if r['verdict'] == 'dup']
    oth = [r for r in sub if r['verdict'] == 'other']
    nop = [r for r in sub if r['verdict'] == 'no_person']
    print('\n%s：删了 %d 个' % (layer, len(sub)))
    print('  骨架也重合（删对了）：%d（%.1f%%）' % (len(dup), 100 * len(dup) / len(sub)))
    print('  骨架不重合（可能删掉了一个人）：%d' % len(oth))
    print('  第二步在那块裁图里找不到人：%d' % len(nop))
    for r in sorted(oth, key=lambda z: z['f'])[:20]:
        print('    %6.2fs 被删框分数 %.2f → 最近框 #%d 分 %s 共点 %d 平均差 %.3f'
              % (r['f'] / 30, r['src_score'], r.get('near_idx', -1),
                 r.get('near_score'), r.get('shared', 0), r.get('dev', 9)))
