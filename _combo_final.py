# -*- coding: utf-8 -*-
"""最终方法对比：所有合理的合并方式 × 自动求最优阈值。

基准：annot.mp4 0-170 s 的 人标所有击球（hits，48 个）。
单路信心：logistic 标定（声音=强度+密度；画面=峰分+峰前后高分占比+密度）。
合并方式：加权平均 / 取最大 / noisy-OR / 对数几率相加 / 逻辑回归融合。
阈值：在「TP - FP 最大」处取（并列时取 F1 更高者）。
另做 4 折时间块交叉验证，防止小样本过拟合。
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
    gt = sorted(float(x) for x in e['hits'] if T0 <= float(x) <= T1)
    ah = [(float(t), float(s)) for t, s in e['auto_hits'] if T0 <= float(t) <= T1]
    vj = json.load(open(os.path.join(ROOT, 'sig', 'vhit_f1cccc0ae621e979.json'),
                        encoding='utf-8'))
    sv = np.asarray(vj['score'], float)
    ve = [(float(t), float(v)) for t, v, _sv in vj['events'] if T0 <= float(t) <= T1]
    return gt, ah, ve, sv


def dens(times, t, win=3.0):
    d = np.abs(np.asarray(times) - t)
    return int(((d <= win) & (d > 0.35)).sum())


def above(sv, t, peak, win=2.0, frac=0.8):
    m = np.abs(sv[:, 0] - t) <= win
    return float((sv[m, 1] >= peak * frac).mean()) if m.any() else 0.0


def a_feats(ah):
    ts = [t for t, _ in ah]
    return np.array([[s, dens(ts, t)] for t, s in ah], float)


def v_feats(ve, sv):
    ts = [t for t, _ in ve]
    return np.array([[v, above(sv, t, v), dens(ts, t)] for t, v in ve], float)


def fit(X, y, l2=1.0, iters=300):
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
        if np.max(np.abs(g)) < 1e-8:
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


def clusters(ah, ve, pa_par, pv_par, sv):
    a, v = nms(ah), nms(ve)
    ap = pred(a_feats(a), pa_par) if a else np.array([])
    vp = pred(v_feats(v, sv), pv_par) if v else np.array([])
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
        out.append({'t': a[i][0], 'pa': float(ap[i]), 'pv': float(vp[j])})
    for i, (t, _) in enumerate(a):
        if i not in ua:
            out.append({'t': t, 'pa': float(ap[i])})
    for j, (t, _) in enumerate(v):
        if j not in uv:
            out.append({'t': t, 'pv': float(vp[j])})
    return sorted(out, key=lambda c: c['t'])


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


def score(c, method, wa, wv, prior):
    pa, pv = c.get('pa'), c.get('pv')
    if method == 'audio':
        return pa if pa is not None else -1
    if method == 'wa':
        if pa is not None and pv is not None:
            return (wa * pa + wv * pv) / (wa + wv)
        return pa if pa is not None else pv
    if method == 'max':
        return max([p for p in (pa, pv) if p is not None])
    if method == 'noisyor':
        v = 1.0
        for p in (pa, pv):
            if p is not None:
                v *= 1 - p
        return 1 - v
    if method == 'odds':
        po = prior / (1 - prior)
        for p in (pa, pv):
            if p is None:
                continue
            p = min(max(p, 1e-6), 1 - 1e-6)
            po *= (p / (1 - p)) / (prior / (1 - prior))
        return po / (1 + po)
    raise ValueError(method)


def lr_feats(c):
    pa, pv = c.get('pa'), c.get('pv')
    la = np.log(max(pa, 1e-6) / max(1 - pa, 1e-6)) if pa is not None else 0.0
    lv = np.log(max(pv, 1e-6) / max(1 - pv, 1e-6)) if pv is not None else 0.0
    return [la, 1.0 if pa is not None else 0.0, lv, 1.0 if pv is not None else 0.0]


def sweep(sc, labels):
    order = np.argsort(-np.asarray(sc))
    sc, labels = np.asarray(sc)[order], np.asarray(labels)[order]
    rows = []
    for k in range(1, len(sc) + 1):
        tp = int(labels[:k].sum())
        fp = k - tp
        prec = tp / k
        rec = tp / 1.0  # 调用方自行除以 GT 数
        rows.append({'thr': float(sc[k - 1]), 'tp': tp, 'fp': fp,
                     'prec': prec, 'rec': rec,
                     'f1': 2 * prec * rec / max(1e-9, prec + rec)})
    return rows


def pick_threshold(rows):
    """TP-FP 最大（并列取 TP 多、再并列取阈值高）。"""
    return max(rows, key=lambda r: (r['tp'] - r['fp'], r['tp'], r['thr']))


def evaluate(gt, clusters_, scores, label=''):
    ui, _ = match([c['t'] for c in clusters_], gt)
    labels = [1 if i in ui else 0 for i in range(len(clusters_))]
    rows = sweep(scores, labels)
    b = pick_threshold(rows)
    f = max(rows, key=lambda r: r['f1'])
    n = len(gt)

    def auc():
        s = np.asarray(scores)
        y = np.asarray(labels)
        p, q = s[y == 1], s[y == 0]
        if not len(p) or not len(q):
            return float('nan')
        return float((p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean())

    return {'thr': b['thr'], 'tp': b['tp'], 'fp': b['fp'], 'fn': n - b['tp'],
            'prec': b['prec'], 'rec': b['tp'] / n,
            'best_f1': f['f1'], 'auc': auc(), 'labels': labels}


def fit_all(gt, ah, ve, sv):
    au, _ = match([t for t, _ in ah], gt)
    vu, _ = match([t for t, _ in ve], gt)
    pa_par = fit(a_feats(ah), [1 if i in au else 0 for i in range(len(ah))])
    pv_par = fit(v_feats(ve, sv), [1 if i in vu else 0 for i in range(len(ve))])
    wa = sum(1 for i in au) / len(ah)
    wv = sum(1 for i in vu) / len(ve)
    return pa_par, pv_par, wa, wv


def main():
    gt, ah, ve, sv = load()
    print('GT(所有击球) = %d；声音 %d；画面 %d' % (len(gt), len(ah), len(ve)))
    pa_par, pv_par, wa, wv = fit_all(gt, ah, ve, sv)
    print('声音标定: w=%s b=%.3f  (单路准确率 %.2f)' % (np.round(pa_par[2], 3), pa_par[3], wa))
    print('画面标定: w=%s b=%.3f  (单路准确率 %.2f)' % (np.round(pv_par[2], 3), pv_par[3], wv))
    cl = clusters(ah, ve, pa_par, pv_par, sv)
    ui, _ = match([c['t'] for c in cl], gt)
    prior = len(ui) / len(cl)
    print('合并事件 %d（命中 %d），先验 %.2f' % (len(cl), len(ui), prior))

    print('\n%-10s %8s %4s %4s %4s %6s %6s %6s' %
          ('方法', '阈值', 'TP', 'FP', 'FN', '可信', '检测', 'AUC'))
    results = {}
    for method in ('audio', 'wa', 'max', 'noisyor', 'odds'):
        sc = [score(c, method, wa, wv, prior) for c in cl]
        r = evaluate(gt, cl, sc)
        results[method] = r
        print('%-10s %8.3f %4d %4d %4d %5.0f%% %5.0f%% %6.3f'
              % (method, r['thr'], r['tp'], r['fp'], r['fn'],
                 100 * r['prec'], 100 * r['rec'], r['auc']))
    # 逻辑回归融合
    X = np.array([lr_feats(c) for c in cl])
    lab = [1 if i in ui else 0 for i in range(len(cl))]
    lr = fit(X, lab)
    sc = pred(X, lr)
    r = evaluate(gt, cl, sc)
    results['lr'] = r
    print('%-10s %8.3f %4d %4d %4d %5.0f%% %5.0f%% %6.3f'
          % ('lr融合', r['thr'], r['tp'], r['fp'], r['fn'],
             100 * r['prec'], 100 * r['rec'], r['auc']))

    # 4 折时间块交叉验证：标定/融合/阈值都在训练块学
    print('\n4 折时间块交叉验证（阈值按训练块 TP-FP 最大选）')
    bounds = np.linspace(T0, T1, 5)
    for method in ('audio', 'wa', 'max', 'noisyor', 'odds', 'lr'):
        tp = fp = fn = 0
        for k in range(4):
            lo, hi = bounds[k], bounds[k + 1]
            tra = [(t, s) for t, s in ah if not (lo <= t < hi)]
            tea = [(t, s) for t, s in ah if lo <= t < hi]
            trv = [(t, s) for t, s in ve if not (lo <= t < hi)]
            tev = [(t, s) for t, s in ve if lo <= t < hi]
            gtr = [g for g in gt if not (lo <= g < hi)]
            gte = [g for g in gt if lo <= g < hi]
            pa_, pv_, wa_, wv_ = fit_all(gtr, tra, trv, sv)
            cltr = clusters(tra, trv, pa_, pv_, sv)
            uitr, _ = match([c['t'] for c in cltr], gtr)
            labtr = [1 if i in uitr else 0 for i in range(len(cltr))]
            prior_ = sum(labtr) / len(cltr)
            if method == 'lr':
                Xtr = np.array([lr_feats(c) for c in cltr])
                lr_ = fit(Xtr, labtr)
                sctr = pred(Xtr, lr_)
            else:
                sctr = [score(c, method, wa_, wv_, prior_) for c in cltr]
            thr = pick_threshold(sweep(sctr, labtr))['thr']
            clte = clusters(tea, tev, pa_, pv_, sv)
            if method == 'lr':
                scte = pred(np.array([lr_feats(c) for c in clte]), lr_)
            else:
                scte = [score(c, method, wa_, wv_, prior_) for c in clte]
            keep = [c['t'] for c, s in zip(clte, scte) if s >= thr]
            u2, uj2 = match(keep, gte)
            tp += len(u2)
            fp += len(keep) - len(u2)
            fn += len(gte) - len(uj2)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        print('%-8s TP=%2d FP=%2d FN=%2d 可信度=%.0f%% 检测率=%.0f%% F1=%.3f'
              % (method, tp, fp, fn, 100 * prec, 100 * rec,
                 2 * prec * rec / max(1e-9, prec + rec)))


if __name__ == '__main__':
    main()
