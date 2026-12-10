# -*- coding: utf-8 -*-
"""只读：看 26.75~27.55 的人工标注里到底有几个人、cici 和 吴 的框重合多少。
不跑模型。
"""
import json

W, H, FPS = 640, 360, 30
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
names, gts = GT['names'], GT['frames']


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


def cont(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    m = min(aa, bb)
    return inter / m if m > 0 else 0.0


for fi in range(int(26.60 * FPS), int(27.60 * FPS), 2):
    g = [([d['bbox'][0] * W, d['bbox'][1] * H, d['bbox'][2] * W, d['bbox'][3] * H], names[d['who']])
         for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]
    tag = []
    for b, n in g:
        tag.append('%s(%.0f,%.0f h%.0f)' % (n, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[3] - b[1]))
    extra = ''
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            c = cont(g[i][0], g[j][0])
            v = iou(g[i][0], g[j][0])
            if c >= 0.2:
                extra += '  [%s/%s 包含%.2f 交并%.2f]' % (g[i][1], g[j][1], c, v)
    print('%.2fs 人数 %d  %s%s' % (fi / FPS, len(g), ' '.join(tag), extra))
