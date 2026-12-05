# -*- coding: utf-8 -*-
"""对比：纯音频锚点 vs 融合击球锚点 对机标球落的影响（annot.mp4 0-170s）。

复用 _combo_final.py 的标定/融合；用 audio48.analyze 在 clean48_175s.npy 上
跑出候选，再调用真实的 audio48.detect_landings。
"""
import json
import os

import numpy as np

import _combo_final as cf
import audio48
from audio48 import read_wav48

ROOT = os.path.dirname(os.path.abspath(__file__))
GT = None


def load_gt():
    st = json.load(open(os.path.join(ROOT, 'app_state.json'), encoding='utf-8'))
    e = st[r'p:\tracknet\annot.mp4']
    return sorted(float(x) for x in e['landings'] if 0 <= float(x) <= 170)


def match(times, gt, tol=0.5):
    pairs = []
    for i, t in enumerate(times):
        for j, g in enumerate(gt):
            if abs(t - g) <= tol:
                pairs.append((abs(t - g), i, j))
    pairs.sort()
    ui, uj = set(), set()
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
    return ui, uj


def metrics(lands, gt):
    lands = sorted(t for t in lands if 0 <= t <= 170)
    ui, uj = match(lands, gt)
    return len(lands), len(ui), len(gt) - len(uj)


def run(ev, anchors, gt, tag, quiet=None):
    lands = [l['t'] for l in audio48.detect_landings(ev, anchors,
                                                     anchors if quiet is None else quiet)]
    n, tp, fn = metrics(lands, gt)
    print('%-26s 锚点 %3d 球落 %2d 命中 %d 误报 %2d 漏 %2d | 可信度 %3.0f%% 检测率 %3.0f%%'
          % (tag, len(anchors), n, tp, n - tp, fn,
             100 * tp / max(1, n), 100 * tp / max(1, len(gt))))


def main():
    gt = load_gt()
    print('人标球落 0-170：%d 个' % len(gt))
    ev = audio48.analyze(read_wav48(os.path.join(ROOT, 'sig', 'clean48_175s.npy')))

    st = json.load(open(os.path.join(ROOT, 'app_state.json'), encoding='utf-8'))
    e = st[r'p:\tracknet\annot.mp4']
    ah = [(float(t), float(s)) for t, s in e['auto_hits'] if 0 <= float(t) <= 170]
    vj = json.load(open(os.path.join(ROOT, 'sig', 'vhit_f1cccc0ae621e979.json'),
                        encoding='utf-8'))
    sv = np.asarray(vj['score'], float)
    ve = [(float(t), float(v)) for t, v, _ in vj['events'] if 0 <= float(t) <= 170]

    # 融合（沿用 0-170 拟合参数）
    aud_all = sorted(float(x) for x in e['hits'] if 0 <= float(x) <= 170)
    pa_par, pv_par, wa, wv = cf.fit_all(aud_all, ah, ve, sv)
    cl = cf.clusters(ah, ve, pa_par, pv_par, sv)
    ui, _ = cf.match([c['t'] for c in cl], aud_all)
    X = np.array([cf.lr_feats(c) for c in cl])
    lr = cf.fit(X, [1 if i in ui else 0 for i in range(len(cl))])
    for c, p in zip(cl, cf.pred(X, lr)):
        c['score'] = float(p)

    run(ev, [t for t, _ in ah], gt, '纯音频 auto_hits（现状）')
    for thr in (0.5, 0.559, 0.65, 0.7, 0.75, 0.8):
        anchors = [c['t'] for c in cl if c['score'] >= thr]
        run(ev, anchors, gt, '融合锚点 >= %.3f' % thr)
    anchors = [c['t'] for c in cl if 'pa' in c and 'pv' in c and c['score'] >= 0.559]
    run(ev, anchors, gt, '仅两路同时命中 >= .559',
        quiet=[c['t'] for c in cl if c['score'] >= 0.559])

    # 额外看一个方向：只用「回合最后一拍」当锚点（后面 2.6s 内没有更高分锚点）
    base = [c for c in cl if c['score'] >= 0.559]
    final = []
    for c in base:
        later = [d for d in base if 0.5 < d['t'] - c['t'] <= 2.6]
        if not later:
            final.append(c['t'])
    run(ev, final, gt, '融合锚点+最后一拍', quiet=[c['t'] for c in base])
    a_final = []
    for t in [x for x, _ in ah]:
        if not any(0.5 < u - t <= 2.6 for u in [x for x, _ in ah]):
            a_final.append(t)
    run(ev, a_final, gt, '纯音频+最后一拍', quiet=[x for x, _ in ah])


if __name__ == '__main__':
    main()
