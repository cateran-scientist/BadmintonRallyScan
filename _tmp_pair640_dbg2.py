# -*- coding: utf-8 -*-
import json
W, H, FPS = 640, 360, 30
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
names, gts = GT['names'], GT['frames']
P = json.load(open('P:/tracknet/_tmp_pair640_out.json', encoding='utf-8'))


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa = (a[2] - a[0]) * (a[3] - a[1]); bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + bb - inter) if (aa + bb - inter) > 0 else 0.0


for p in P[:6]:
    fi = int(round(p['t'] * FPS))
    g = [([d['bbox'][0]*W, d['bbox'][1]*H, d['bbox'][2]*W, d['bbox'][3]*H], d['who']) for d in gts[fi] if d.get('who') is not None and d['who'] >= 0]
    print('t=%.2f fi=%d' % (p['t'], fi))
    print('  bi', [round(v,1) for v in p['bi']], 'hsrc', p['hsrc'][0], 'h256', p['h256'][0], 'h640', p['h640'][0])
    for gb, who in g:
        print('   gt', names[who], [round(v,1) for v in gb], 'h=%.1f' % (gb[3]-gb[1]), 'iou_bi=%.3f' % iou(p['bi'], gb))
