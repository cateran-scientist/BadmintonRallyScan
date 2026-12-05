# -*- coding: utf-8 -*-
"""回合切分参数扫描（逐行同口径：直接调用 job._segment，输入来自真实流水线 dump）。

用法: venv/Scripts/python.exe _t_segscan.py
"""
import os, sys, threading, types
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rally_stream as RS
import eval_hits

ROOT = os.path.dirname(os.path.abspath(__file__))
H, R, _, _ = eval_hits.load(os.path.join(ROOT, 'app_state.json'))
Z = np.load(os.path.join(ROOT, 'sig', 'segdump.npz'))
HITS = [(float(a), float(b)) for a, b in Z['hits']]

job = RS.DetectJob(os.path.join(ROOT, 'annot.mp4'), 0.0, 600.63)
job.stopped = True
with job._m_lock:
    job._mt, job._mn, job._ma = Z['mt'], Z['mn'], Z['ma']
job.pass_start = float(Z['pass_start'])
END = float(Z['end_bound'])

BASE = dict(gap=RS.GAP, EDGE_SPAN=RS.EDGE_SPAN, EDGE_PEAK=RS.EDGE_PEAK,
            MERGE_GAP=RS.MERGE_GAP, VALLEY_LOW=RS.VALLEY_LOW, VALLEY_RUN=RS.VALLEY_RUN,
            VALLEY_MIN_SEG=RS.VALLEY_MIN_SEG, VALLEY_HITS=RS.VALLEY_HITS,
            PRE=RS.PRE, POST=RS.POST)

def apply(p):
    job.gap = p['gap']
    RS.EDGE_SPAN = p['EDGE_SPAN']; RS.EDGE_PEAK = p['EDGE_PEAK']
    RS.MERGE_GAP = p['MERGE_GAP']
    RS.VALLEY_LOW = p['VALLEY_LOW']; RS.VALLEY_RUN = p['VALLEY_RUN']
    RS.VALLEY_MIN_SEG = p['VALLEY_MIN_SEG']; RS.VALLEY_HITS = p['VALLEY_HITS']
    RS.PRE = p['PRE']; RS.POST = p['POST']

def run(p, label=''):
    apply(p)
    segs = job._segment(HITS, END, final=True)
    G = [(s['start'], s['end']) for s in segs]
    h, m, ms, f = eval_hits.eval_rally(R, G)
    f1 = 2 * h / max(1, 2 * h + m + ms + f)
    dur = sorted(e - s for s, e in G)
    med = dur[len(dur)//2] if dur else 0
    print('  %-34s 段 %3d 命中 %2d 合并 %2d 漏 %2d 误 %2d  F1 %.3f  段长中位 %5.1f'
          % (label, len(G), h, m, ms, f, f1, med), flush=True)
    return dict(f1=f1, h=h, m=m, ms=ms, f=f, nseg=len(G), med=med, G=G)

print('候选 %d  人工 %d 拍 / %d 回合' % (len(HITS), len(H), len(R)))
print('\n=== 基线（当前线上常量）===')
base = run(BASE, 'BASE')
print('\n=== 单参数敏感度 ===')
grid = [
 ('gap',        [1.6, 2.0, 2.4, 2.89, 3.4, 4.0]),
 ('EDGE_SPAN',  [0.0, 0.4, 0.8, 1.2, 1.6, 2.4]),
 ('EDGE_PEAK',  [0.005, 0.008, 0.010, 0.014, 0.020, 0.030]),
 ('MERGE_GAP',  [0.0, 0.2, 0.4, 0.8, 1.5, 3.0]),
 ('VALLEY_LOW', [0.004, 0.008, 0.012, 0.020, 0.030, 0.045]),
 ('VALLEY_RUN', [0.8, 1.2, 1.6, 2.0, 3.0, 4.0]),
 ('VALLEY_MIN_SEG', [2.0, 3.0, 5.0, 7.0, 10.0, 15.0]),
 ('VALLEY_HITS', [0, 1, 2, 3]),
 ('POST',       [0.2, 0.4, 0.6, 0.9, 1.2, 1.6]),
 ('PRE',        [0.0, 0.1, 0.25, 0.4]),
]
for k, vals in grid:
    print(' [%s]' % k)
    for v in vals:
        p = dict(BASE); p[k] = v
        run(p, '%s=%s' % (k, v))
