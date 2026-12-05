# -*- coding: utf-8 -*-
"""实验 v2：给每一路事件算「信心」，再合成「机标击球」总信心。

相比 v1：
* 单路信心不再只看原始分数，而是用「分数 + 近 3 秒同类事件密度」等特征做
  小型 logistic 标定（画面再加「峰周围 ±2s 高分占比」）；
* 合成用对数几率相加（等价于独立证据的贝叶斯合并），单路事件回到该路自身概率；
* 4 折时间块交叉验证给诚实数字。

尺子仍是 annot.mp4 0-170 s 的 人标击球（声音） hits_audible；另附 hits 对照。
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
    allh = sorted(float(x) for x in e['hits'] if T0 <= float(x) <= T1)
    ah = [(float(t), float(s)) for t, s in e['auto_hits'] if T0 <= float(t) <= T1]
    vj = json.load(open(os.path.join(ROOT, 'sig', 'vhit_f1cccc0ae621e979.json'),
                        encoding='utf-8'))
    sv = np.asarray(vj['score'], float)
    ve = [(float(t), float(v)) for t, v, _sv in vj['events'] if T0 <= float(t) <= T1]
    return aud, allh, ah, ve, sv


def density(times, t, win=3.0, excl=0.35):
    d = np.abs(np.asarray(times) - t)
    return int(((d <= win) & (d > excl)).sum())


def above_frac(sv, t, peak, win=2.0, frac=0.8):
    d = np.abs(sv[:, 0] - t)
    m = d <= win
    return float((sv[m, 1] >= peak * frac).mean()) if m.any() else 0.0


def audio_feats(ah):
    ts = [t for t, _ in ah]
    return np.array([[s, density(ts, t)] for t, s in ah], float)


def video_feats(ve, sv):
    ts = [t for t, _ in ve]
    return np.array([[v, above_frac(sv, t, v), density(ts, t)] for t, v in ve], float)


def fit_logistic(X, y, l2=1.0, iters=200):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    A = np.column_stack([Z, np.ones(len(Z))])
    w = np.zeros(A.shape[1])
    l2v = np.full(A.shape[1], l2)
    l2v[-1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        W = np.clip(p * (1 - p), 1e-6, None)
        g = A.T @ (p - y) + l2v * w
        H = A.T @ (A * W[:, None]) + np.diag(l2v)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return (mu, sd, w[:-1], float(w[-1]))


def apply_logistic(X, par):
    mu, sd, w, b = par
    Z = (np.asarray(X, float) - mu) / sd
    return 1.0 / (1.0 + np.exp(-(Z @ w + b)))


def nms(ev, gap=DEDUP_GAP):
    out = []
    for t, s in sorted(ev):
        if out and t - out[-1][0] < gap:
            if s > out[-1][1]:
                out[-1] = (t, s)
        else:
            out.append((t, s))
    return out


def build_clusters(ah, ve, pa, pv):
    """同一路去重后配对；保留每路事件的标定概率。"""
    a = nms(ah)
    v = nms(ve)
    a_p = apply_logistic(audio_feats(a), pa) if a else np.array([])
    v_p = apply_logistic(video_feats(v, SV), pv) if v else np.array([])
    pairs = []
    for i, (ta, _) in enumerate(a):
        for j, (tv, _) in enumerate(v):
            d = abs(ta - tv)
            if d <= PAIR_GAP:
                pairs.append((d, i, j))
    pairs.sort()
    ua, uv = set(), set()
    out = []
    for d, i, j in pairs:
        if i in ua or j in uv:
            continue
        ua.add(i)
        uv.add(j)
        out.append({'t': a[i][0], 'pa': float(a_p[i]), 'pv': float(v_p[j])})
    for i, (t, _) in enumerate(a):
        if i not in ua:
            out.append({'t': t, 'pa': float(a_p[i])})
    for j, (t, _) in enumerate(v):
        if j not in uv:
            out.append({'t': t, 'pv': float(v_p[j])})
    out.sort(key=lambda c: c['t'])
    return out


def match(times, gt, tol=TOL):
    pairs = []
    for i, t in enumerate(times):
        for j, g in enumerate(gt):
            d = abs(t - g)
            if d <= tol:
                pairs.append((d, i, j))
    pairs.sort()
    ui, uj = set(), set()
    for d, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
    return ui, uj


def auc(sc, lab):
    s = np.asarray(sc, float)
    y = np.asarray(lab, int)
    p, n = s[y == 1], s[y == 0]
    if not len(p) or not len(n):
        return float('nan')
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())


def sweep(sc, lab, gt_n):
    order = np.argsort(-np.asarray(sc))
    sc, lab = np.asarray(sc)[order], np.asarray(lab)[order]
    rows = []
    for k in range(1, len(sc) + 1):
        if k < len(sc) and sc[k] == sc[k - 1]:
            continue
        tp = int(lab[:k].sum())
        prec = tp / k
        rec = tp / gt_n
        rows.append({'thr': float(sc[k - 1]), 'tp': tp, 'fp': k - tp, 'fn': gt_n - tp,
                     'prec': prec, 'rec': rec,
                     'f1': 2 * prec * rec / max(1e-9, prec + rec)})
    return rows


def total(c, prior):
    po = prior / max(1e-9, 1 - prior)
    for p in (c.get('pa'), c.get('pv')):
        if p is None:
            continue
        p = min(max(p, 1e-6), 1 - 1e-6)
        po *= (p / (1 - p)) / (prior / max(1e-9, 1 - prior))
    return po / (1 + po)


def run(gt, ah, ve, tag, verbose=True):
    au, _ = match([t for t, _ in ah], gt)
    vu, _ = match([t for t, _ in ve], gt)
    pa_lab = [1 if i in au else 0 for i in range(len(ah))]
    pv_lab = [1 if i in vu else 0 for i in range(len(ve))]
    pa = fit_logistic(audio_feats(ah), pa_lab)
    pv = fit_logistic(video_feats(ve, SV), pv_lab)
    # 单路
    pa_s = apply_logistic(audio_feats(ah), pa)
    pv_s = apply_logistic(video_feats(ve, SV), pv)
    if verbose:
        print('\n===== %s (GT=%d) =====' % (tag, len(gt)))
        print('声音 %d 事件：可信度 %.0f%% 检测率 %.0f%% AUC(标定后) %.3f'
              % (len(ah), 100 * sum(pa_lab) / len(ah), 100 * len(au) / len(gt), auc(pa_s, pa_lab)))
        print('画面 %d 事件：可信度 %.0f%% 检测率 %.0f%% AUC(标定后) %.3f'
              % (len(ve), 100 * sum(pv_lab) / len(ve), 100 * len(vu) / len(gt), auc(pv_s, pv_lab)))
        print('声音模型 mu=%s sd=%s w=%s b=%.2f' % (np.round(pa[0], 3), np.round(pa[1], 3), np.round(pa[2], 3), pa[3]))
        print('画面模型 mu=%s sd=%s w=%s b=%.2f' % (np.round(pv[0], 3), np.round(pv[1], 3), np.round(pv[2], 3), pv[3]))
    cl = build_clusters(ah, ve, pa, pv)
    ui, _ = match([c['t'] for c in cl], gt)
    lab = [1 if i in ui else 0 for i in range(len(cl))]
    prior = sum(lab) / len(cl)
    sc = [total(c, prior) for c in cl]
    rows = sweep(sc, lab, len(gt))
    b = max(rows, key=lambda r: (r['f1'], r['tp'] - r['fp']))
    if verbose:
        print('合并 %d 事件（命中 %d），先验 %.2f，AUC %.3f' % (len(cl), sum(lab), prior, auc(sc, lab)))
        print('合并 bestF1: thr=%.3f TP=%d FP=%d FN=%d 可信度=%.0f%% 检测率=%.0f%%'
              % (b['thr'], b['tp'], b['fp'], b['fn'], 100 * b['prec'], 100 * b['rec']))
        for target in (0.85, 0.90, 0.95):
            cand = [r for r in rows if r['prec'] >= target]
            if cand:
                r = max(cand, key=lambda x: x['rec'])
                print('  可信度>=%.0f%%: thr=%.3f TP=%d FP=%d FN=%d 检测率=%.0f%%'
                      % (100 * target, r['thr'], r['tp'], r['fp'], r['fn'], 100 * r['rec']))
    return cl, lab, prior, rows


def cv(gt, ah, ve):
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
        au, _ = match([t for t, _ in tra], gtr)
        vu, _ = match([t for t, _ in trv], gtr)
        pa = fit_logistic(audio_feats(tra), [1 if i in au else 0 for i in range(len(tra))])
        pv = fit_logistic(video_feats(trv, SV), [1 if i in vu else 0 for i in range(len(trv))])
        cltr = build_clusters(tra, trv, pa, pv)
        ui, _ = match([c['t'] for c in cltr], gtr)
        lab = [1 if i in ui else 0 for i in range(len(cltr))]
        prior = sum(lab) / len(cltr)
        rows = sweep([total(c, prior) for c in cltr], lab, len(gtr))
        thr = max(rows, key=lambda r: (r['f1'], r['tp'] - r['fp']))['thr']
        clte = build_clusters(tea, tev, pa, pv)
        keep = [c['t'] for c in clte if total(c, prior) >= thr]
        ui2, uj2 = match(keep, gte)
        tp += len(ui2)
        fp += len(keep) - len(ui2)
        fn += len(gte) - len(uj2)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    print('CV 合并: TP=%d FP=%d FN=%d 可信度=%.0f%% 检测率=%.0f%% F1=%.3f'
          % (tp, fp, fn, 100 * prec, 100 * rec, 2 * prec * rec / max(1e-9, prec + rec)))


if __name__ == '__main__':
    aud, allh, ah, ve, SV = load()
    run(aud, ah, ve, '尺子=人标击球（声音）')
    run(allh, ah, ve, '尺子=人标所有击球（含无声音击球）')
    print('\n===== 4 折时间块交叉验证（尺子=人标击球（声音）） =====')
    cv(aud, ah, ve)
