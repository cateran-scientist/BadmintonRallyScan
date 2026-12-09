# -*- coding: utf-8 -*-
"""人体解析试水：SegFormer-B0(18 类，服装解析) 在小人裁剪上能不能分开
   「上衣 / 短裤 / 鞋 / 手臂皮肤 / 腿皮肤」，以及它在本机 CPU 上的真实速度。

用户 12-10 00:2x 的两条：
  - 「先用 SegFormer-B0 或 SCHP 在 200~300 张裁剪上试一次，只回答一个问题」→ 本脚本 Part B/C
  - 「顺便看看性能」→ Part A（单张耗时 / 全片折算）

只读 annot.mp4 / pose_tracks / identity_labels；新增 models/parse/ 与几张图。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort

import _t_paths as P

ROOT = Path('P:/tracknet')
VAR = 'ylp640_256'
VW, VH = 1920.0, 1080.0
CROP_EXPAND = 1.25
MIN_CONF = 0.30
N_CROP = int(sys.argv[sys.argv.index('--n') + 1]) if '--n' in sys.argv else 240
RES = int(sys.argv[sys.argv.index('--res') + 1]) if '--res' in sys.argv else 512
MODEL = ROOT / 'models' / 'parse' / (sys.argv[sys.argv.index('--model') + 1]
                                     if '--model' in sys.argv else 'model_fp32.onnx')
CFG = json.load(open(ROOT / 'models/parse/config.json', encoding='utf-8'))
I2L = {int(k): v for k, v in CFG['id2label'].items()}
NL = len(I2L)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# 只关心这几类（其余并入「其它」）
KEY = {'Upper-clothes': 4, 'Pants': 6, 'Skirt': 5, 'Dress': 7,
       'Left-shoe': 9, 'Right-shoe': 10, 'Left-leg': 12, 'Right-leg': 13,
       'Left-arm': 14, 'Right-arm': 15, 'Face': 11, 'Hair': 2}

PT = json.load(open(P.pose_json(VAR), encoding='utf-8'))
ROWS = PT['rows']
HN, LBD = P.load_idlab(VAR)
ASSIGN = {int(k): v for k, v in LBD['assign'].items()}
SEG = {t: [(s['f0'], s['f1'], i, s['who']) for i, s in enumerate(v)] for t, v in ASSIGN.items()}


def who_of(tid, f):
    for (f0, f1, i, w) in SEG.get(tid, []):
        if f0 <= f <= f1:
            return i, w
    return None


sess = ort.InferenceSession(str(MODEL), providers=['CPUExecutionProvider'])
ish = sess.get_inputs()[0].name
osh = [o.name for o in sess.get_outputs()]
print('模型 %s（%.1f MB）' % (MODEL.name, MODEL.stat().st_size / 1e6))
print('输入 %s %s   输出 %s' % (ish, sess.get_inputs()[0].shape, [(o.name, o.shape) for o in sess.get_outputs()]))
print()

cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))


def infer(crop):
    """crop: BGR uint8 任意尺寸（正方形优先）→ 标签图（同尺寸，uint8）"""
    s = cv2.resize(crop, (RES, RES), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(s, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None, ...].astype(np.float32)
    lg = sess.run(None, {ish: x})[0]
    if lg.ndim == 4 and lg.shape[1] != NL:
        lg = lg.transpose(0, 3, 1, 2)
    lb = lg[0].argmax(0).astype(np.uint8)
    return cv2.resize(lb, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST), lg


# 挑裁剪：按框高分层（small 90~160 / mid 160~320），全片均匀取
picks = []
for n, r in enumerate(ROWS):
    for e in r['dets']:
        bb = e.get('bbox')
        if not bb or len(bb) < 4:
            continue
        bh = (bb[3] - bb[1]) * VH
        bw = (bb[2] - bb[0]) * VW
        if bh < 90 or bh > 340 or bw < 40:
            continue
        w_ = who_of(e['id'], n)
        if w_ is None or w_[1] < 0:
            continue
        picks.append((n, e, w_[1], bh, bw))
print('候选裁剪 %d 个（框高 90~340 px）' % len(picks))
step = max(1, len(picks) // N_CROP)
picks = picks[::step][:N_CROP]
print('取 %d 个用于计时与统计' % len(picks))
print()

# ---------------- Part A：计时 ----------------
# 一帧解一次即可，但为了准确，按裁剪实际解码（同 lab3 的口径）
cam = {}
times = []
labels = []; masks = []; bboxes = []; metainfo = []
_for = {}
idx = 0
for (n, e, w_, bh, bw) in picks:
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, fr = cap.read()
    if not ok:
        continue
    bb = e['bbox']
    cx, cy = (bb[0] + bb[2]) / 2 * VW, (bb[1] + bb[3]) / 2 * VH
    side = max(bw, bh) * CROP_EXPAND
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(VW, cx + side / 2)); y1 = int(min(VH, cy + side / 2))
    if x1 - x0 < 32 or y1 - y0 < 32:
        continue
    crop = fr[y0:y1, x0:x1]
    t0 = time.perf_counter()
    lb, lg = infer(crop)
    dt = (time.perf_counter() - t0) * 1000
    times.append(dt)
    # bbox 在裁剪内的相对位置
    rx0 = int(bb[0] * VW - x0); ry0 = int(bb[1] * VH - y0)
    rx1 = int(bb[2] * VW - x0); ry1 = int(bb[3] * VH - y0)
    labels.append(lb); masks.append((rx0, ry0, rx1, ry1))
    bboxes.append((x0, y0))
    metainfo.append((n, w_, bh, crop.copy()))
    idx += 1

times = np.array(times)
print('Part A 速度（SegFormer-B0 ONNX，%d×%d，CPU）' % (RES, RES))
print('  单张：中位 %.1f ms  p10 %.1f  p90 %.1f  （%d 张，含预处理与后处理）'
      % (np.median(times), np.percentile(times, 10), np.percentile(times, 90), len(times)))
print('  全片 18552 张折算：%.1f 分钟' % (np.median(times) * 18552 / 1000 / 60))
print()

# ---------------- Part B：分类覆盖 ----------------
frac = np.zeros((len(labels), NL), np.float32)
for i, (lb, (x0, y0, x1, y1)) in enumerate(zip(labels, masks)):
    roi = lb[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if roi.size == 0:
        continue
    tot = roi.size
    for j in range(NL):
        frac[i, j] = float((roi == j).sum()) / tot

print('Part B 框内像素的类别覆盖（%d 张小人裁剪，中位 %%）' % len(labels))
order = np.argsort(-np.median(frac, 0))
for j in order:
    if np.median(frac[:, j]) < 0.002:
        continue
    print('  %-14s 中位 %5.1f%%   p10 %5.1f%%   p90 %5.1f%%   出现率(≥2%%) %5.1f%%'
          % (I2L[j], 100 * np.median(frac[:, j]), 100 * np.percentile(frac[:, j], 10),
             100 * np.percentile(frac[:, j], 90), 100 * float((frac[:, j] >= 0.02).mean())))
print()

# 分层：框高 <160 vs ≥160
for lo, hi, tag in ((90, 160, '小（框高 90~160 px）'), (160, 341, '中（框高 160~340 px）')):
    sel = [i for i, m in enumerate(metainfo) if lo <= m[2] < hi]
    if len(sel) < 5:
        continue
    print('  %s  n=%d：上衣 %4.1f%% / 裤 %4.1f%% / 鞋 %4.1f%% / 手臂 %4.1f%% / 腿 %4.1f%% / 脸 %4.1f%%'
          % (tag, len(sel),
             100 * np.median(frac[sel, 4]), 100 * np.median(frac[sel, 6]),
             100 * np.median(frac[sel, 9] + frac[sel, 10]),
             100 * np.median(frac[sel, 14] + frac[sel, 15]),
             100 * np.median(frac[sel, 12] + frac[sel, 13]),
             100 * np.median(frac[sel, 11])))
print()

# ---------------- Part C：每个人各类的亮度 ----------------
print('Part C 每人「解析类」的真实亮度 L（同一批裁剪，框内中位）——黑短裤 / 白鞋能不能分开？')
print('%-8s %5s %14s %14s %14s %14s %14s' % ('姓名', 'n', '上衣L', '裤L', '鞋L', '手臂L', '腿L'))
print('（每格：中位(10%-90% 分位) —— 括号里越窄，这一类颜色越稳定）')
for w_ in sorted({m[1] for m in metainfo}):
    row = [i for i, m in enumerate(metainfo) if m[1] == w_]
    if len(row) < 8:
        continue
    vals = {}
    for jn in ('上衣', '裤', '鞋', '手臂', '腿'):
        vals[jn] = []
    for i in row:
        fr_img = metainfo[i][3]
        lab_img = labels[i]
        x0, y0, x1, y1 = masks[i]
        y1 = min(y1, fr_img.shape[0]); x1 = min(x1, fr_img.shape[1])
        if y1 - y0 < 8 or x1 - x0 < 8:
            continue
        sub = fr_img[max(0, y0):y1, max(0, x0):x1]
        sl = lab_img[max(0, y0):y1, max(0, x0):x1]
        L = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
        for jn, ids in (('上衣', (4,)), ('裤', (6, 5, 7)), ('鞋', (9, 10)),
                        ('手臂', (14, 15)), ('腿', (12, 13))):
            m_ = np.isin(sl, ids)
            if m_.sum() >= max(20, 0.005 * m_.size):
                vals[jn].append(float(np.median(L[m_])))
    def fmt(a):
        if len(a) < 3:
            return '%12s' % '—'
        return '%5.0f(%3.0f-%3.0f)' % (np.median(a), np.percentile(a, 10), np.percentile(a, 90))
    print('%-8s %5d %s %s %s %s %s' % (HN[w_][:8], len(row), fmt(vals['上衣']), fmt(vals['裤']),
                                       fmt(vals['鞋']), fmt(vals['手臂']), fmt(vals['腿'])))
print()

# ---------------- Part D：可视化（只看 上衣 / 裤；中文走 PIL） ----------------
from PIL import Image, ImageDraw, ImageFont

F = 'C:/Windows/Fonts/msyh.ttc'
FB = 'C:/Windows/Fonts/msyhbd.ttc'
f_t = ImageFont.truetype(FB, 21)
f_c = ImageFont.truetype(F, 15)
f_l = ImageFont.truetype(F, 14)

C_UP = np.array([60, 60, 235], np.float32)      # BGR → 屏上红：上衣
C_PA = np.array([235, 150, 50], np.float32)     # BGR → 屏上蓝：裤裙

TILE = 288
by_w = {}
for i_, m_ in enumerate(metainfo):
    by_w.setdefault(m_[1], []).append(i_)
ex = []
for w_ in sorted(by_w):
    lst = by_w[w_]
    ex.append(lst[len(lst) // 3])
    ex.append(lst[-1 - len(lst) // 4])
ex = ex[:12]

tiles = []
caps = []
for i_ in ex:
    crop = metainfo[i_][3]
    lab_ = labels[i_]
    m_up = lab_ == 4
    m_pa = np.isin(lab_, (5, 6, 7))
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    base = (0.55 * cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)).astype(np.float32)
    vis = base.copy()
    vis[m_up] = 0.25 * base[m_up] + 0.75 * C_UP
    vis[m_pa] = 0.25 * base[m_pa] + 0.75 * C_PA
    x0, y0, x1, y1 = masks[i_]
    x1 = min(x1, vis.shape[1]); y1 = min(y1, vis.shape[0])
    cv2.rectangle(vis, (max(0, x0), max(0, y0)), (max(0, x1 - 1), max(0, y1 - 1)), (150, 150, 150), 1)
    t = cv2.resize(vis.astype(np.uint8), (TILE, TILE), interpolation=cv2.INTER_AREA)
    f_ = frac[i_]
    caps.append('%s 框高%d  上衣%.0f%% 裤%.0f%%' % (HN[metainfo[i_][1]][:6], metainfo[i_][2],
                                                   100 * f_[4], 100 * (f_[5] + f_[6] + f_[7])))
    tiles.append(t)

COLS = 4
ROWS = max(1, (len(tiles) + COLS - 1) // COLS)
canvas = np.full((56 + ROWS * (TILE + 24), TILE * COLS + 8 * (COLS + 1), 3), 18, np.uint8)
for i_, t_ in enumerate(tiles):
    r_, c_ = divmod(i_, COLS)
    X = 8 + c_ * (TILE + 8); Y = 56 + r_ * (TILE + 24)
    canvas[Y:Y + TILE, X:X + TILE] = t_

img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
d = ImageDraw.Draw(img)
d.text((10, 6), 'SegFormer-B0 服装解析（18 类）在 1.25× 框裁剪上的结果', font=f_t, fill=(238, 238, 238))
d.text((10, 32), '只画「上衣」（红）与「裤裙」（蓝），其余一律灰掉；细灰框 = 检测框；右上角数字 = 框高、框内该类别占比。',
       font=f_l, fill=(158, 158, 158))
for i_, t_ in enumerate(tiles):
    r_, c_ = divmod(i_, COLS)
    X = 8 + c_ * (TILE + 8); Y = 56 + r_ * (TILE + 24) + TILE + 3
    d.text((X, Y), caps[i_], font=f_c, fill=(192, 192, 192))
out = P.out('parse_try.png')
img.save(out)
print('已写', out.name, '(%d 张)' % len(tiles))
