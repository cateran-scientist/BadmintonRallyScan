# -*- coding: utf-8 -*-
"""交叉验证：比较不同的「单路信心特征组合」与「合成方式」的泛化表现。

4 折时间块（0-42.5 / 42.5-85 / 85-127.5 / 127.5-170 s）：
标定、先验、阈值都在训练块上学，只在测试块上用。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
T0, T1 = 0.0, 170.0
TOL = 0.5
PAIR_GAP = 0.35
DEDUP_GAP = 0.35


def load():
    st = json.load(open(os.path.join(ROOT, 'app_state.json'), encoding='utf-8'))
    e = st[r'p:\tracknet\annot.mp4']
    aud = sorted(float(x) for x in e['hits_audible'] if T0 <= float(x) <= T1)
    ah = [(float(t), float(s)) for t, s in e['auto_hits'] if T0 <= float(t) <= T1]
    vj = json.load(open(os.path.join(ROOT, 'sig', 'vhit_f1cccc0ae621e979.json'),
                        encoding='utf-8'))
    sv = np.asarray(vj['score'], float)
    ve = [(float(t), float(v)) for t, v, _sv in vj['events'] if T0 <= float(t) <= T1]
    return aud, ah, ve, sv


def dens(times, t, win=3.0):
    d = np.abs(np.asarray(times) - t)
    return int(((d <= win) & (d > 0.35)).sum())


def a_feats(ah, names):
    ts = [t for t, _ in ah]
    cols = []
    for n in names:
        if n == 's':
            cols.append([s for _, s in ah])
        elif n == 'dens':
            cols.append([dens(ts, t) for t, _ in ah])
        elif n == 'local':
            cols.append([s - np.median([s2 for t2, s2 in ah
                                        if 0 < abs(t2 - t) <= 3.0] or [s])
                         for t, s in ah])
    return np.array(cols, float).T


def v_feats(ve, sv, names):
    ts = [t for t, _ in ve]
    cols = []
    for n in names:
        if n == 'peak':
            cols.append([v for _, v in ve])
        elif n == 'above':
            cols.append([_above(sv, t, v) for t, v in ve])
        elif n == 'dens':
            cols.append([dens(ts, t) for t, _ in ve])
    return np.array(cols, float).T


def _above(sv, t, peak, win=2.0):
    m = np.abs(sv[:, 0] - t) <= win
    return float((sv[m, 1] >= peak * 0.8).mean()) if m.any() else 0.0


def fit(X, y, l2=1.0, iters=200):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    A = np.column_stack([(X - mu) / sd, np.ones(len(X))])
    w = np.zeros(A.shape[1])
    l2v = np.full(A.shape[1], l2)
    l2v[-1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(A @ w)))
        W = np.clip(p * (1 - p), 1e-6, None)
        g = A.T @ (p - y) + l2v * w
        H = A.T @ (A * W[:, None]) + np.diag(l2v)
        try:
            w -= np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
    return mu, sd, w[:-1], float(w[-1])


def pred(X, par):
    mu, sd, w, b = par
    return 1 / (1 + np.exp(-(((np.asarray(X, float) - mu) / sd) @ w + b)))


def nms(ev):
    out = []
    for t, s in sorted(ev):
        if out and t - out[-1][0] < DEDUP_GAP:
            if s > out[-1][1]:
                out[-1] = (t, s)
        else:
            out.append((t, s))
    return out


def clusters(ah, ve, pa, pv, afn, vfn, sv):
    a, v = nms(ah), nms(ve)
    ap = pred(afn(a), pa)
    vp = pred(vfn(v, sv), pv)
    pairs = []
    for i, (ta, _) in enumerate(a):
        for j, (tv, _) in enumerate(v):
            if abs(ta - tv) <= PAIR_GAP:
                pairs.append((abs(ta - tv), i, j))
    pairs.sort()
    ua, uv, out = set(), set(), []
    for _, i, j in pairs:
        if i in ua or j in uv:
            continue
        ua.add(i)
        uv.add(j)
        out.append((a[i][0], float(ap[i]), float(vp[j])))
    for i, (t, _) in enumerate(a):
        if i not in ua:
            out.append((t, float(ap[i]), None))
    for j, (t, _) in enumerate(v):
        if j not in uv:
            out.append((t, None, float(vp[j])))
    return sorted(out)


def match(times, gt):
    pairs = []
    for i, t in enumerate(times):
        for j, g in enumerate(gt):
            if abs(t - g) <= TOL:
                pairs.append((abs(t - g), i, j))
    pairs.sort()
    ui, uj = set(), set()
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
    return ui, uj


def combine(p, scheme, prior):
    if scheme == 'wa':
        return (0.85 * p[0] + 0.6 * p[1]) / 1.45 if p[0] is not None and p[1] is not None \
            else (p[0] if p[0] is not None else p[1])
    if scheme == 'prod':
        po = prior / (1 - prior)
        for x in p:
            if x is None:
                continue
            x = min(max(x, 1e-6), 1 - 1e-6)
            po *= (x / (1 - x)) / (prior / (1 - prior))
        return po / (1 + po)


def sweep(sc, lab):
    order = np.argsort(-np.asarray(sc))
    sc, lab = np.asarray(sc)[order], np.asarray(lab)[order]
    rows = []
    for k in range(1, len(sc) + 1):
        tp = int(lab[:k].sum())
        prec = tp / k
        rec = tp / len(lab) if False else None
        rows.append((float(sc[k - 1]), tp, k - tp))
    return rows


def block_eval(gt, ah, ve, sv, aname, vname, scheme):
    bounds = np.linspace(T0, T1, 5)
    tp = fp = fn = 0
    for k in range(4):
        lo, hi = bounds[k], bounds[k + 1]
        tra = [(t, s) for t, s in ah if not (lo <= t < hi)]
        tea = [(t, s) for t, s in ah if lo <= t < hi]
        trv = [(t, s) for t, s in ve if not (lo <= t < hi)]
        tev = [(t, s) for t, s in ve if lo <= t < hi]
        gtr = [g for g in gt if not (lo <= g < hi)]
        gte = [g for g in gt if lo <= g < hi]
        afn = lambda x: a_feats(x, aname)
        vfn = lambda x, y: v_feats(x, y, vname)
        au, _ = match([t for t, _ in tra], gtr)
        vu, _ = match([t for t, _ in trv], gtr)
        pa = fit(afn(tra), [1 if i in au else 0 for i in range(len(tra))])
        pv = fit(vfn(trv, sv), [1 if i in vu else 0 for i in range(len(trv))])
        cltr = clusters(tra, trv, pa, pv, afn, vfn, sv)
        uitr, _ = match([c[0] for c in cltr], gtr)
        lab = [1 if i in uitr else 0 for i in range(len(cltr))]
        prior = sum(lab) / len(cltr)
        rows = sweep([combine((c[1], c[2]), scheme, prior) for c in cltr], lab)
        best = max(rows, key=lambda r: (2 * (r[1] / max(1, r[1] + r[2])) * (r[1] / max(1, len(gtr)))
                                       / max(1e-9, (r[1] / max(1, r[1] + r[2])) + (r[1] / max(1, len(gtr))))))
        thr = best[0]
        clte = clusters(tea, tev, pa, pv, afn, vfn, sv)
        keep = [c[0] for c in clte if combine((c[1], c[2]), scheme, prior) >= thr]
        ui2, uj2 = match(keep, gte)
        tp += len(ui2)
        fp += len(keep) - len(ui2)
        fn += len(gte) - len(uj2)
    return tp, fp, fn


if __name__ == '__main__':
    aud, ah, ve, sv = load()
    print('GT=%d 声音=%d 画面=%d' % (len(aud), len(ah), len(ve)))
    print('%-22s %-12s %4s %4s %4s %5s %5s' % ('声音特征', '画面特征', 'TP', 'FP', 'FN', '可信', '检测'))
    for an in (['s'], ['s', 'dens'], ['s', 'local', 'dens']):
        for vn in (['peak'], ['peak', 'above'], ['peak', 'above', 'dens']):
            tp, fp, fn = block_eval(aud, ah, ve, sv, an, vn, 'prod')
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            print('%-22s %-12s %4d %4d %4d %5.0f%% %5.0f%%'
                  % ('+'.join(an), '+'.join(vn), tp, fp, fn, 100 * prec, 100 * rec))
