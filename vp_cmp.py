# -*- coding: utf-8 -*-
"""画一张对比大图：击球 / 落地 / 疑似球鞋声 的时频图 + 波形。"""
import json
import numpy as np
import cv2
import vp_evt as E
import vp_plot2 as P

SR = 48000
rows = json.load(open('sig/ev_lib2.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')
clips = json.load(open('sig/clips.json', encoding='utf-8'))


def seg_of(t, pre=0.03, post=0.25):
    i0 = max(0, int((t - pre) * SR))
    i1 = min(len(x), int((t + post) * SR))
    return x[i0:i1]


def parse(p):
    # clips/SHOE_03_t012.34.wav
    base = p.split('\\')[-1].split('/')[-1].replace('.wav', '')
    kind, rest = base.split('_', 1)
    tt = float(rest.split('_t')[1])
    return kind.lower(), tt


groups = []
for key in ('hit', 'land', 'shoe'):
    for p in clips[key]:
        k, tt = parse(p)
        groups.append((k, tt))

# 每类取 4 个
sel = {}
for k, tt in groups:
    sel.setdefault(k, [])
    if len(sel[k]) < 4:
        sel[k].append(tt)
print({k: len(v) for k, v in sel.items()})

rowsimg = []
for k in ('hit', 'land', 'shoe'):
    for tt in sel[k]:
        s = seg_of(tt)
        a = np.abs(s)
        pk = int(np.argmax(a))
        s = s[max(0, pk - int(0.01 * SR)):pk + int(0.18 * SR)]
        rowsimg.append((k, tt, s))

W = 560
RH = 260 + 90
cols = 4
nrow = 3
canvas = np.full((RH * nrow, W * cols, 3), 25, np.uint8)
for idx, (k, tt, s) in enumerate(rowsimg):
    r = idx // cols
    c = idx % cols
    tmp = 'sig/_tmp_spec.png'
    P.render(s, tmp, title='%s  t=%.2f' % (k.upper(), tt), dur=0.19)
    sp = cv2.imread(tmp)
    tmp2 = 'sig/_tmp_wave.png'
    P.render_wave(s, tmp2, width=W, h=90)
    wv = cv2.imread(tmp2)
    canvas[r * RH:r * RH + 260, c * W:(c + 1) * W] = sp
    canvas[r * RH + 260:(r + 1) * RH, c * W:(c + 1) * W] = wv

cv2.imwrite('sig/cmp_three.png', canvas)
print('已保存 sig/cmp_three.png  %dx%d' % (canvas.shape[1], canvas.shape[0]))
