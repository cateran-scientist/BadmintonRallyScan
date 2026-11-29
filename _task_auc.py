# -*- coding: utf-8 -*-
"""候选级别的可分性：音频强度 / 运动峰值 / 两者组合，各自对“是不是真击球”的 AUC"""
import csv
import json
import numpy as np

near = np.load('sig/mot_near.npy')
mt = np.arange(len(near)) / 10.0
st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
H = np.array(sorted(st[KEY]['hits']))

rows = list(csv.DictReader(open('sig/audio_hits.csv')))
T = np.array([float(r['t']) for r in rows])
S = np.array([float(r['strength']) for r in rows])


def mpk(t, a=-0.3, b=0.55):
    i0 = max(0, int(np.searchsorted(mt, t + a)))
    i1 = min(len(near), int(np.searchsorted(mt, t + b, side='right')))
    return float(near[i0:i1].max()) if i1 > i0 else 0.0


M = np.array([mpk(t) for t in T])
y = np.array([np.min(np.abs(H - t)) <= 0.4 for t in T])
print('候选 %d，其中真击球 %d，假 %d' % (len(T), y.sum(), (~y).sum()))


def auc(score, label):
    order = np.argsort(score)
    r = np.empty(len(score), float)
    r[order] = np.arange(1, len(score) + 1)
    n1 = label.sum()
    n0 = len(label) - n1
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


print('AUC  音频 strength      %.3f' % auc(S, y))
print('AUC  近场运动峰值        %.3f' % auc(M, y))
z = lambda v: (v - v.mean()) / v.std()
for w in (0.3, 0.5, 0.7):
    print('AUC  %.1f*audio+%.1f*motion  %.3f' % (w, 1 - w, auc(w * z(S) + (1 - w) * z(M), y)))

print('\n真击球候选：strength p10/50/90 %s  运动 p10/50/90 %s' %
      (np.percentile(S[y], [10, 50, 90]).round(2), np.percentile(M[y], [10, 50, 90]).round(3)))
print('假候选：  strength p10/50/90 %s  运动 p10/50/90 %s' %
      (np.percentile(S[~y], [10, 50, 90]).round(2), np.percentile(M[~y], [10, 50, 90]).round(3)))

# 若把候选按“运动峰值>=0.030 且 strength>=1.1”过滤，剩多少、丢多少真击球
for mth in (0.025, 0.030, 0.035):
    keep = M >= mth
    print('motion>=%.3f：保留 %d/%d，真击球保留 %d/%d' %
          (mth, keep.sum(), len(keep), (keep & y).sum(), y.sum()))
