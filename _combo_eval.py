# -*- coding: utf-8 -*-
"""实验：把「机标击球（声音）」与「机标击球（画面）」合成「机标击球」总信心。

基准：annot.mp4 0-170 s 的 人标击球（声音） hits_audible；
另附 人标所有击球 hits 做对照（标注里还包含无声音的击球，用 hits_audible
当尺子会把它们算成误报——第二份表就是为了看清这一点）。
只用 numpy，不引入新依赖。
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
T0, T1 = 0.0, 170.0
TOL = 0.5           # 与人标匹配的容差（秒）
PAIR_GAP = 0.35     # 声音/画面视为同一次击球的时间差上限
DEDUP_GAP = 0.35    # 同一路里这么近的两个峰视为重复（人标最短间隔 0.54s）


def load():
    st = json.load(open(os.path.join(ROOT, 'app_state.json'), encoding='utf-8'))
    e = st[r'p:\tracknet\annot.mp4']
    aud = sorted(float(x) for x in e['hits_audible'] if T0 <= float(x) <= T1)
    allh = sorted(float(x) for x in e['hits'] if T0 <= float(x) <= T1)
    ah = [(float(t), float(s)) for t, s in e['auto_hits'] if T0 <= float(t) <= T1]
    vj = json.load(open(os.path.join(ROOT, 'sig', 'vhit_f1cccc0ae621e979.json'),
                        encoding='utf-8'))
    ve = [(float(t), float(v)) for t, v, _sv in vj['events'] if T0 <= float(t) <= T1]
    return aud, allh, ah, ve


def nms(ev, gap=DEDUP_GAP):
    """同一路去重：保留分数更高的那个。"""
    ev = sorted(ev)
    out = []
    for t, s in ev:
        if out and t - out[-1][0] < gap:
            if s > out[-1][1]:
                out[-1] = (t, s)
        else:
            out.append((t, s))
    return out


def build_clusters(ah, ve):
    """先同一路去重，再按时间就近配对声音/画面（不跨事件串联）。"""
    ah, ve = nms(ah), nms(ve)
    pairs = []
    for i, (ta, sa) in enumerate(ah):
        for j, (tv, sv) in enumerate(ve):
            d = abs(ta - tv)
            if d <= PAIR_GAP:
                pairs.append((d, i, j))
    pairs.sort()
    ua, uv = set(), set()
    clusters = []
    for d, i, j in pairs:
        if i in ua or j in uv:
            continue
        ua.add(i)
        uv.add(j)
        clusters.append({'t': ah[i][0], 'a': ah[i][1], 'v': ve[j][1]})
    for i, (t, s) in enumerate(ah):
        if i not in ua:
            clusters.append({'t': t, 'a': s})
    for j, (t, s) in enumerate(ve):
        if j not in uv:
            clusters.append({'t': t, 'v': s})
    clusters.sort(key=lambda c: c['t'])
    return clusters


def match(times, gt, tol=TOL):
    """1-1 匹配（距离从近到远贪心），返回 (命中的机标下标集合, 命中的人标下标集合)。"""
    pairs = []
    ga = np.asarray(gt)
    for i, t in enumerate(times):
        for j in range(len(gt)):
            d = abs(t - ga[j])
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


def fit_logistic(x, y, l2=1.0, iters=100):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mu = float(x.mean()) if len(x) else 0.0
    sd = float(x.std()) if len(x) else 1.0
    sd = sd or 1.0
    z = (x - mu) / sd
    A = np.column_stack([z, np.ones_like(z)])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        W = np.clip(p * (1 - p), 1e-6, None)
        g = A.T @ (p - y) + l2 * np.r_[w[0], 0.0]
        H = A.T @ (A * W[:, None]) + l2 * np.diag([1.0, 0.0])
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return (mu, sd, float(w[0]), float(w[1]))


def apply_logistic(x, par):
    mu, sd, w, b = par
    z = (np.asarray(x, float) - mu) / (sd or 1.0)
    return 1.0 / (1.0 + np.exp(-(w * z + b)))


def auc(scores, labels):
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    pos, neg = s[y == 1], s[y == 0]
    if not len(pos) or not len(neg):
        return float('nan')
    return float((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


def sweep(scores, labels, gt_n):
    order = np.argsort(-np.asarray(scores))
    scores = np.asarray(scores)[order]
    labels = np.asarray(labels)[order]
    rows = []
    for k in range(1, len(scores) + 1):
        if k < len(scores) and scores[k] == scores[k - 1]:
            continue
        tp = int(labels[:k].sum())
        fp = k - tp
        prec = tp / k
        rec = tp / gt_n
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        rows.append({'thr': float(scores[k - 1]), 'tp': tp, 'fp': fp,
                     'fn': gt_n - tp, 'prec': prec, 'rec': rec, 'f1': f1})
    return rows


def best_f1(rows):
    return max(rows, key=lambda r: (r['f1'], r['tp'] - r['fp']))


def at_precision(rows, target):
    cand = [r for r in rows if r['prec'] >= target]
    return max(cand, key=lambda r: r['rec']) if cand else None


def combine(c, pa_par, pv_par, scheme, wa, wv, prior):
    pa = apply_logistic([c['a']], pa_par)[0] if 'a' in c else None
    pv = apply_logistic([c['v']], pv_par)[0] if 'v' in c else None
    if scheme == 'audio':
        return pa if pa is not None else -1.0
    if scheme == 'video':
        return pv if pv is not None else -1.0
    if scheme == 'wa':
        if pa is not None and pv is not None:
            return (wa * pa + wv * pv) / (wa + wv)
        return pa if pa is not None else pv
    if scheme == 'max':
        return max([p for p in (pa, pv) if p is not None])
    if scheme == 'noisyor':
        v = 1.0
        if pa is not None:
            v *= 1 - pa
        if pv is not None:
            v *= 1 - pv
        return 1 - v
    if scheme == 'prod':
        # 两路独立证据：先都换算成相对先验的似然比，再相乘；
        # 单路时回到该路自己的标定概率（与贝叶斯一致）
        po = prior / max(1e-9, 1 - prior)
        for p in (pa, pv):
            if p is None:
                continue
            p = min(max(p, 1e-6), 1 - 1e-6)
            po *= (p / (1 - p)) / (prior / max(1e-9, 1 - prior))
        return po / (1 + po)
    raise ValueError(scheme)


def report(tag, gt, ah, ve):
    print('\n===== %s：GT=%d 声音=%d 画面=%d =====' % (tag, len(gt), len(ah), len(ve)))
    au, _ = match([t for t, _ in ah], gt)
    vu, _ = match([t for t, _ in ve], gt)
    a_lab = [1 if i in au else 0 for i in range(len(ah))]
    v_lab = [1 if i in vu else 0 for i in range(len(ve))]
    for name, ev, lab in (('声音', ah, a_lab), ('画面', ve, v_lab)):
        m = len(lab) and sum(lab) or 0
        print('%s：事件 %d 命中 %d 误报 %d 可信度 %.0f%% 检测率 %.0f%%'
              % (name, len(ev), m, len(ev) - m, 100 * m / max(1, len(ev)), 100 * m / len(gt)))
    pa_par = fit_logistic([s for _, s in ah], a_lab)
    pv_par = fit_logistic([s for _, s in ve], v_lab)
    pa = apply_logistic([s for _, s in ah], pa_par)
    pv = apply_logistic([s for _, s in ve], pv_par)
    print('单路 AUC：声音 %.3f  画面 %.3f' % (auc(pa, a_lab), auc(pv, v_lab)))

    cl = build_clusters(ah, ve)
    times = [c['t'] for c in cl]
    ui, _ = match(times, gt)
    lab = [1 if i in ui else 0 for i in range(len(cl))]
    prior = sum(lab) / len(cl)
    wa = sum(a_lab) / max(1, len(a_lab))
    wv = sum(v_lab) / max(1, len(v_lab))
    print('合并后事件 %d（命中 %d），权重 wa=%.2f wv=%.2f，先验=%.2f'
          % (len(cl), sum(lab), wa, wv, prior))
    print('%-8s %8s %4s %4s %4s %5s %5s %5s' %
          ('方案', 'thr', 'TP', 'FP', 'FN', '可信', '检测', 'F1'))
    for scheme in ('audio', 'video', 'wa', 'max', 'noisyor', 'prod'):
        sc = [combine(c, pa_par, pv_par, scheme, wa, wv, prior) for c in cl]
        rows = sweep(sc, lab, len(gt))
        b = best_f1(rows)
        print('%-8s %8.3f %4d %4d %4d %5.0f%% %5.0f%% %5.3f  (AUC %.3f)'
              % (scheme, b['thr'], b['tp'], b['fp'], b['fn'],
                 100 * b['prec'], 100 * b['rec'], b['f1'], auc(sc, lab)))
    # 推荐方案在若干个「可信度优先」工作点上的样子
    sc = [combine(c, pa_par, pv_par, 'prod', wa, wv, prior) for c in cl]
    rows = sweep(sc, lab, len(gt))
    print('prod 工作点：')
    for target in (0.80, 0.85, 0.90, 0.95):
        r = at_precision(rows, target)
        if r:
            print('  可信度>=%.0f%%: thr=%.3f TP=%d FP=%d FN=%d 检测率=%.0f%% 可信度=%.0f%%'
                  % (100 * target, r['thr'], r['tp'], r['fp'], r['fn'],
                     100 * r['rec'], 100 * r['prec']))
    for fp_budget in (0, 1, 2, 3, 5):
        r = max((x for x in rows if x['fp'] <= fp_budget), key=lambda x: x['tp'], default=None)
        if r:
            print('  允许 %d 个误报: thr=%.3f TP=%d FP=%d 检测率=%.0f%% 可信度=%.0f%%'
                  % (fp_budget, r['thr'], r['tp'], r['fp'], 100 * r['rec'], 100 * r['prec']))
    return cl, lab, pa_par, pv_par, wa, wv, prior


def cv(gt, ah, ve, scheme):
    """4 折时间块交叉验证：标定/权重/阈值都在训练块学，测试块只应用。"""
    bounds = np.linspace(T0, T1, 5)
    tp = fp = fn = 0
    for k in range(4):
        lo, hi = bounds[k], bounds[k + 1]
        tr_a = [(t, s) for t, s in ah if not (lo <= t < hi)]
        te_a = [(t, s) for t, s in ah if lo <= t < hi]
        tr_v = [(t, s) for t, s in ve if not (lo <= t < hi)]
        te_v = [(t, s) for t, s in ve if lo <= t < hi]
        gtr = [g for g in gt if not (lo <= g < hi)]
        gte = [g for g in gt if lo <= g < hi]
        au, _ = match([t for t, _ in tr_a], gtr)
        vu, _ = match([t for t, _ in tr_v], gtr)
        pa_par = fit_logistic([s for _, s in tr_a], [1 if i in au else 0 for i in range(len(tr_a))])
        pv_par = fit_logistic([s for _, s in tr_v], [1 if i in vu else 0 for i in range(len(tr_v))])
        wa = sum(1 for i in au) / max(1, len(tr_a))
        wv = sum(1 for i in vu) / max(1, len(tr_v))
        cltr = build_clusters(tr_a, tr_v)
        uitr, _ = match([c['t'] for c in cltr], gtr)
        labtr = [1 if i in uitr else 0 for i in range(len(cltr))]
        prior = sum(labtr) / max(1, len(cltr))
        sctr = [combine(c, pa_par, pv_par, scheme, wa, wv, prior) for c in cltr]
        thr = best_f1(sweep(sctr, labtr, len(gtr)))['thr']
        clte = build_clusters(te_a, te_v)
        scte = [combine(c, pa_par, pv_par, scheme, wa, wv, prior) for c in clte]
        keep = [c['t'] for c, s in zip(clte, scte) if s >= thr]
        uite, ujte = match(keep, gte)
        tp += len(uite)
        fp += len(keep) - len(uite)
        fn += len(gte) - len(ujte)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return tp, fp, fn, prec, rec


def main():
    aud, allh, ah, ve = load()
    report('以 人标击球（声音） 为尺子', aud, ah, ve)
    report('以 人标所有击球 为尺子（含无声音击球）', allh, ah, ve)

    print('\n===== 4 折时间块交叉验证 =====')
    for scheme in ('audio', 'video', 'wa', 'max', 'noisyor', 'prod'):
        tp, fp, fn, prec, rec = cv(aud, ah, ve, scheme)
        print('%-8s TP=%2d FP=%2d FN=%2d 可信度=%.0f%% 检测率=%.0f%% F1=%.3f'
              % (scheme, tp, fp, fn, 100 * prec, 100 * rec,
                 2 * prec * rec / max(1e-9, prec + rec)))


if __name__ == '__main__':
    main()
