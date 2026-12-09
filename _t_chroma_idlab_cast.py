# -*- coding: utf-8 -*-
"""检验「张华那 7 个错是不是全片色偏漂移造成的」。

做法：缓存里每个检测框都带一圈背景环颜色 bg(a,b)（基本是地板/场地）——
      同一帧里所有检测框的 bg 中位数，就是这一帧的场景色偏估计。
      把它从每个检测框的 34 段颜色里减掉（等价于逐帧白平衡），重算指纹，再看 C / D2。

只读，不写生产文件。
"""
import json
from itertools import combinations

import numpy as np

ROOT = 'P:/tracknet/'
z = np.load(ROOT + 'sig/chroma_idlab_stats_ylp640_256.npz', allow_pickle=True)
META, MEAN, CONF, BG, BGN = z['meta'], z['mean'], z['conf'], z['bg'], z['bgn'].ravel()
NS, D = 34, 68
frame = META[:, 0].astype(int); tid = META[:, 1].astype(int); segi = META[:, 2].astype(int)
who = META[:, 3].astype(int); f0a = META[:, 4].astype(int); f1a = META[:, 5].astype(int)
key = {}
for k in range(len(frame)):
    key.setdefault((tid[k], segi[k]), []).append(k)

try:
    NAMES = list(json.load(open(ROOT + 'labels/identity_labels_ylp640_256.json', encoding='utf-8'))['data']['names'])
except Exception:
    NAMES = []


def nm(w):
    return NAMES[w] if 0 <= w < len(NAMES) else '#%d' % w


# ---------- 1) 逐帧色偏 ----------
uf = np.unique(frame)
cast = np.zeros((uf.max() + 1, 2), np.float32)
ok = np.zeros(uf.max() + 1, bool)
for f in uf:
    m = (frame == f) & (BGN > 0)
    if m.sum() >= 2:
        cast[f] = np.median(BG[m], 0); ok[f] = True
print('有场景色偏估计的帧：%d / %d' % (ok.sum(), len(uf)))
print('\n按分钟看场景色偏（a, b）：')
for t in range(0, 601, 60):
    m = ok & (np.arange(len(ok)) >= t * 25) & (np.arange(len(ok)) < (t + 60) * 25)
    if m.sum() < 20:
        continue
    c = np.median(cast[m], 0)
    print('  %d:%02d  a %+6.2f  b %+6.2f   （%d 帧）' % (t // 60, t % 60, c[0], c[1], m.sum()))

# 漂移幅度：最大分钟中位与最小分钟中位之差
mins = []
for t in range(0, 600, 60):
    m = ok & (np.arange(len(ok)) >= t * 25) & (np.arange(len(ok)) < (t + 60) * 25)
    if m.sum() >= 20:
        mins.append(np.median(cast[m], 0))
mins = np.array(mins)
print('  首末分钟色偏离散 %.2f（a）/ %.2f（b）' % (np.ptp(mins[:, 0]), np.ptp(mins[:, 1])))


# ---------- 2) 两种指纹 ----------
def build(MIN, MEANX):
    segs = []
    for (t, s), ks in key.items():
        ks = np.array(sorted(ks))
        if len(ks) < MIN:
            continue
        segs.append(dict(tid=t, who=int(who[ks[0]]), f0=int(f0a[ks[0]]), f1=int(f1a[ks[0]]), ks=ks))
    segs.sort(key=lambda x: (x['who'], x['f0']))
    for i, sx in enumerate(segs):
        sx['sid'] = i
    FP = np.zeros((len(segs), D), np.float32)
    for sx in segs:
        ks = sx['ks']
        V = MEANX[ks].reshape(len(ks), D)
        Wc = np.where(CONF[ks] > 0, CONF[ks], 0).repeat(2, 1).astype(np.float32)
        Vf = np.where(Wc > 0, V, np.nan)
        cm = np.nanmedian(Vf, 0); cm = np.where(np.isfinite(cm), cm, 0.0)
        V2 = np.where(Wc > 0, V, cm)
        o = np.argsort(V2, 0); Vs = np.take_along_axis(V2, o, 0); Ws = np.take_along_axis(Wc, o, 0)
        cw = np.cumsum(Ws, 0); half = cw[-1] / 2.0
        idx = np.clip((cw < half).sum(0), 0, len(ks) - 1)
        FP[sx['sid']] = Vs[idx, np.arange(D)]
    return segs, FP


def cosang(u, v):
    nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if nu < 1e-9 or nv < 1e-9:
        return np.nan
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, float(u @ v) / (nu * nv))))))


def wcosang(u, v, wt):
    su = float((u * u * wt).sum()); sv = float((v * v * wt).sum())
    if su < 1e-12 or sv < 1e-12:
        return np.nan
    return float(np.degrees(np.arccos(max(-1.0, min(1.0, float((u * v * wt).sum()) / np.sqrt(su * sv))))))


def wdist(u, v, wt):
    return float(np.sqrt((((u - v) ** 2) * wt).sum()))


def eer(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    A = A[np.isfinite(A)]; B = B[np.isfinite(B)]
    auc = float((B[:, None] > A[None, :]).mean() + 0.5 * (B[:, None] == A[None, :]).mean())
    vs = np.unique(np.concatenate([A, B])); ths = (vs[:-1] + vs[1:]) / 2
    if len(ths) > 800:
        ths = ths[np.linspace(0, len(ths) - 1, 800).astype(int)]
    err = np.array([(A > t).mean() + (B <= t).mean() for t in ths]) / 2
    k = int(np.argmin(err))
    return auc, 100 * float(err[k]), float(ths[k]), float(A.max()), float(B.min())


CAST = cast[frame]
MEAN_CS = MEAN - CAST[:, None, :].astype(np.float32)

for MIN in (12, 20):
    print('\n' + '=' * 92)
    print('MIN=%d' % MIN)
    print('=' * 92)
    for tag, MX in (('原始', MEAN), ('逐帧扣场景色偏', MEAN_CS)):
        segs, FP = build(MIN, MX)
        NF = 5; fold = np.array([(s['sid'] * 7919 + 13) % NF for s in segs])
        r_log = np.log1p(np.hypot(FP.reshape(len(FP), NS, 2)[:, :, 0], FP.reshape(len(FP), NS, 2)[:, :, 1]))
        X68 = FP; X102L = np.concatenate([FP, r_log.astype(np.float32)], 1)
        intra = [(a, b) for a, b in combinations(segs, 2) if a['who'] == b['who']]
        inter = [(a, b) for a, b in combinations(segs, 2)
                 if a['who'] != b['who'] and min(a['f1'], b['f1']) - max(a['f0'], b['f0']) + 1 >= 5]

        def fit(Xm, kk):
            tr = [Xm[a['sid']] - Xm[b['sid']] for (a, b) in intra
                  if int(fold[a['sid']]) not in kk and int(fold[b['sid']]) not in kk]
            S = np.stack(tr); s2 = (S ** 2).mean(0); lam = float(s2.mean())
            return 1.0 / (s2 + 0.1 * lam + 0.0025)

        res = {'C': ([], []), 'D2': ([], [])}
        for (a, b) in intra + inter:
            kk = frozenset((int(fold[a['sid']]), int(fold[b['sid']])))
            w68, w102 = fit(X68, kk), fit(X102L, kk)
            i, j = a['sid'], b['sid']
            w = 0 if a['who'] == b['who'] else 1
            res['C'][w].append(wdist(X68[i], X68[j], w68))
            res['D2'][w].append(wcosang(X102L[i], X102L[j], w102))
        line = '  %-16s' % tag
        for k in ('C', 'D2'):
            auc, e, t, amax, bmin = eer(res[k][0], res[k][1])
            line += '  %s AUC %.3f EER %5.2f%% 阈 %6.2f |' % (k, auc, e, t)
        print(line)

        # 张华那几个对
        if tag == '原始':
            base = None
        thC = eer(res['C'][0], res['C'][1])[2]
        zhang = []
        for (a, b) in intra:
            if a['who'] == b['who'] and nm(a['who']) == '张华':
                kk = frozenset((int(fold[a['sid']]), int(fold[b['sid']])))
                d = wdist(X68[a['sid']], X68[b['sid']], fit(X68, kk))
                zhang.append((min(len(a['ks']), len(b['ks'])), d))
        if zhang:
            z = np.array([d for _, d in zhang])
            print('      张华同人 %d 对：d 中位 %.2f，最大 %.2f，>阈 %.1f%%'
                  % (len(z), np.median(z), z.max(), 100 * (z > thC).mean()))
