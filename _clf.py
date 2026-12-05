"""训练分类器：把大量候选压成「击球」。

正样本 = 可闻击球附近的最强候选（本体）
负样本 = 其余候选（球鞋声/回声/落地声/人声）

用逻辑回归 + 留一交叉验证看真实泛化能力。
特征全部是物理量（频带抬升谱 + 时域冲击性），不掺任何画面信息。
"""
import json
import numpy as np

SR = 48000
CLEAN_END = 175.0

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
H = np.array(sorted(float(x) for x in d.get('hits') or []))
H = H[H < CLEAN_END]

x = np.load('sig/clean48_175s.npy')

# ---------- 候选生成（ENV=3 / FLUX=4 并集）----------
w, h = int(0.005 * SR), int(0.001 * SR)
n = 1 + (len(x) - w) // h
idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
e = np.sqrt((x[idx] ** 2).mean(1))


def local_bg(e, win_ms):
    bw = max(3, int(win_ms)); bg = np.empty_like(e)
    for i in range(len(e)):
        a = max(0, i - bw); b = max(a + 1, i - 3)
        bg[i] = np.median(e[a:b])
    return bg


bg = np.maximum(np.maximum(local_bg(e, 150), local_bg(e, 300)), local_bg(e, 800))
ratio = 20 * np.log10((e + 1e-9) / (bg + 1e-9))
et = np.arange(len(e)) / 1000.0

NFFT, HOP = 1024, 256
nfr = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nfr)[:, None]
S = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1))
flux = np.sum(np.maximum(0, np.diff(S, axis=0)), axis=1)
fl_t = (np.arange(len(flux)) * HOP + NFFT / 2) / SR
fbg = np.empty_like(flux)
for i in range(len(flux)):
    a = max(0, i - 30); b = max(a + 1, i - 2)
    fbg[i] = np.median(flux[a:b])
fr = 20 * np.log10((flux + 1e-9) / (fbg + 1e-9))


def peaks_of(sig, thr, min_gap_s, times):
    pk = np.flatnonzero((sig > thr) & (sig >= np.r_[sig[0], sig[:-1]]) & (sig >= np.r_[sig[1:], sig[-1]]))
    kept = []
    for p in pk:
        if kept and (times[p] - times[kept[-1]]) < min_gap_s:
            if sig[p] > sig[kept[-1]]:
                kept[-1] = p
        else:
            kept.append(p)
    return np.array([times[p] for p in kept])


cand = np.sort(np.unique(np.round(np.r_[peaks_of(ratio, 3, .06, et),
                                        peaks_of(fr, 4, .06, fl_t)], 3)))
print('候选 %d 个' % len(cand))

# ---------- 特征 ----------
WIN = np.hanning(1024)
f = np.fft.rfftfreq(1024, 1 / SR)
NB = 20
ef = np.geomspace(150, 12000, NB + 1)
fm = (f >= 150) & (f < 12000)


def frame(a, b):
    seg = x[a:b]
    if len(seg) < 1024:
        seg = np.pad(seg, (0, 1024 - len(seg)))
    return np.abs(np.fft.rfft(seg[:1024] * WIN, n=1024)) ** 2


def feats(t0):
    i0 = int(max(0, (t0 - .06) * SR)); i1 = int(min(len(x), (t0 + .12) * SR))
    b0 = int(max(0, (t0 - .35) * SR)); b1 = int(max(1, (t0 - .06) * SR))
    if i1 - i0 < 1024 or b1 - b0 < 1024:
        return None
    cur, pre = frame(i0, i1), frame(b0, b1)
    d = np.clip(10 * np.log10((cur[fm] + 1e-12) / (pre[fm] + 1e-12)), -30, 60)
    fq = f[fm]
    bands = np.array([d[(fq >= ef[i]) & (fq < ef[i + 1])].mean() for i in range(NB)])
    pw = cur[fm] + 1e-12
    tot = float((10 ** (d / 10.0)).sum())
    # 时域冲击性
    ia, ib = int(max(0, (t0 - .05) * 1000)), int(min(len(e), (t0 + .12) * 1000))
    ea = e[ia:ib]
    if len(ea) < 20:
        return None
    pk = int(np.argmax(ea)); thr = ea[pk] * .35
    lo = pk
    while lo > 0 and ea[lo] > thr:
        lo -= 1
    rise_ms = (pk - lo) * 1.0
    dur_ms = float((ea > thr).sum())
    sharp = float(ea[pk:].sum() / max(ea[:pk + 1].sum(), 1e-9))
    return np.r_[bands, d.mean(), d.max(),
                 float((fq * pw).sum() / pw.sum()),
                 float(np.exp(np.log(pw).mean()) / pw.mean()),
                 float((10 ** (d[fq >= 3500] / 10)).sum() / max(tot, 1e-12)),
                 float((10 ** (d[fq < 1200] / 10)).sum() / max(tot, 1e-12)),
                 rise_ms, dur_ms, sharp,
                 float(20 * np.log10(np.sqrt((x[i0:i1] ** 2).mean()) + 1e-9))]


FEATS = []
FT = []
for t in cand:
    fv = feats(float(t))
    if fv is None:
        continue
    FEATS.append(fv); FT.append(t)
FEATS = np.array(FEATS); FT = np.array(FT)
print('特征矩阵 %s' % (FEATS.shape,))

# ---------- 标签 ----------
y = np.zeros(len(FT))
for i, t in enumerate(FT):
    if len(A) and np.min(np.abs(A - t)) <= 0.30:
        y[i] = 1
print('正样本 %d / 负样本 %d' % (int(y.sum()), int((1 - y).sum())))

# ---------- 逻辑回归（numpy 自己实现）+ 留一 CV ----------
def standardize(X):
    mu = X.mean(0); sd = X.std(0) + 1e-9
    return (X - mu) / sd


def fit_logreg(X, y, lam=1.0, iters=300):
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        z = Xb @ w
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        g = Xb.T @ (p - y) / len(X) + lam * np.r_[w[:-1], 0] / len(X)
        W = np.maximum(p * (1 - p), 1e-6)
        H = Xb.T @ (Xb * W[:, None]) / len(X) + lam * np.diag(np.r_[np.ones(X.shape[1]), 0]) / len(X)
        try:
            step = np.linalg.solve(H + 1e-6 * np.eye(len(H)), g)
        except np.linalg.LinAlgError:
            break
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auc(scores, y):
    order = np.argsort(scores)
    r = np.empty(len(scores)); r[order] = np.arange(1, len(scores) + 1)
    # 处理并列
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return .5
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


# 5 折交叉验证（按时间分段，避免相邻样本泄漏）
nfold = 5
fold = np.zeros(len(y), int)
order = np.argsort(FT)
for i, idx in enumerate(order):
    fold[idx] = min(nfold - 1, int(i * nfold / len(order)))

for lam in (0.03, 0.1, 0.3, 1.0, 3.0):
    oof = np.zeros(len(y))
    for k in range(nfold):
        tr, te = fold != k, fold == k
        Xs = standardize(FEATS[tr])
        w = fit_logreg(Xs, y[tr], lam=lam)
        Xt = standardize(FEATS[te])
        oof[te] = 1 / (1 + np.exp(-np.clip(np.hstack([Xt, np.ones((len(Xt), 1))]) @ w, -30, 30)))
    a = auc(oof, y)
    # 在这个 AUC 下能达到的 (检测率, 可信度) 组合
    best = None
    for th in np.unique(np.round(oof, 4)):
        if th <= 0 or th >= 1:
            continue
        tp = int(((oof >= th) & (y == 1)).sum())
        fp = int(((oof >= th) & (y == 0)).sum())
        rec = tp / max(1, y.sum())
        prec = tp / max(1, tp + fp)
        if rec >= 0.95 and (best is None or prec > best[1]):
            best = (rec, prec, th, tp, fp)
    print('  lam=%.2f  OOF AUC=%.3f  检测率≥95%%时最高可信度=%s'
          % (lam, a, ('%.1f%% (阈值%.3f, TP=%d FP=%d)' % (100 * best[1], best[2], best[3], best[4])) if best else '达不到'))
