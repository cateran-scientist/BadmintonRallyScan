"""单特征可分性诊断 + 正样本纯化（每拍只留本体）。

上一轮 AUC 0.628 的问题：正样本 292 个 = 45 拍 × 6.5 个邻域候选，
里面绝大多数是回声/余音，模型学的是"击球附近的东西长什么样"，不是"击球本身长什么样"。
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

# 候选（ENV=3 / FLUX=4）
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

# ---------- 特征 ----------
WIN = np.hanning(1024)
f = np.fft.rfftfreq(1024, 1 / SR)
fm = (f >= 150) & (f < 12000)
NB = 20
ef = np.geomspace(150, 12000, NB + 1)
fq_all = f[fm]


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
    fq = fq_all
    bands = np.array([d[(fq >= ef[i]) & (fq < ef[i + 1])].mean() if ((fq >= ef[i]) & (fq < ef[i + 1])).any() else 0.0
                      for i in range(NB)])
    pw = cur[fm] + 1e-12
    tot = float((10 ** (d / 10.0)).sum())
    ia, ib = int(max(0, (t0 - .05) * 1000)), int(min(len(e), (t0 + .12) * 1000))
    ea = e[ia:ib]
    if len(ea) < 20:
        return None
    pk = int(np.argmax(ea)); thr = ea[pk] * .35
    lo = pk
    while lo > 0 and ea[lo] > thr:
        lo -= 1
    rise_ms = float(pk - lo)
    dur_ms = float((ea > thr).sum())
    sharp = float(ea[pk:].sum() / max(ea[:pk + 1].sum(), 1e-9))
    return dict(bands=bands,
                dmean=float(d.mean()), dmax=float(d.max()),
                centroid=float((fq * pw).sum() / pw.sum()),
                flat=float(np.exp(np.log(pw).mean()) / pw.mean()),
                hf=float((10 ** (d[fq >= 3500] / 10)).sum() / max(tot, 1e-12)),
                lf=float((10 ** (d[fq < 1200] / 10)).sum() / max(tot, 1e-12)),
                rise_ms=rise_ms, dur_ms=dur_ms, sharp=sharp,
                level=float(20 * np.log10(np.sqrt((x[i0:i1] ** 2).mean()) + 1e-9)),
                env_peak=float(ratio[ia:ib].max()),
                flux_peak=float(fr.max() if False else 0.0))


F = []
for t in cand:
    fv = feats(float(t))
    if fv is None:
        continue
    F.append(fv)
T = cand[:len(F)]
print('候选 %d  特征 %d' % (len(F), len(F)))

# ---------- 纯化正样本：每拍只留「最强」的那个候选 ----------
def auc1(a, b):
    """a(正) b(负) 的 AUC（用秩和公式）"""
    if len(a) == 0 or len(b) == 0:
        return .5
    allv = np.r_[a, b]
    order = np.argsort(allv)
    r = np.empty(len(allv)); r[order] = np.arange(1, len(allv) + 1)
    s = allv[order]; i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return (r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


print()
print('=== 单特征可分性（正=45拍的最强候选；负=其余全部候选）===')
# 选本体：每拍附近 0.30s 内 dmax 最大的候选
body_idx = []
for a in A:
    near = np.flatnonzero(np.abs(T - a) <= 0.30)
    if len(near) == 0:
        continue
    body_idx.append(near[np.argmax([F[i]['dmax'] for i in near])])
body_idx = np.array(sorted(set(body_idx)))
mask = np.zeros(len(F), bool); mask[body_idx] = True
print('本体 %d 个（应≈45），其余负样本 %d 个' % (mask.sum(), (~mask).sum()))

rows = []
for k in ('dmax', 'dmean', 'centroid', 'flat', 'hf', 'lf', 'rise_ms', 'dur_ms', 'sharp', 'level', 'env_peak'):
    v = np.array([f[k] for f in F])
    a = auc1(v[mask], v[~mask])
    rows.append((abs(a - .5), k, a, v[mask].mean(), v[~mask].mean()))
for _, k, a, mp, mn in sorted(rows, reverse=True):
    print('  %-10s AUC=%.3f   击球均值 %.2f   其他均值 %.2f' % (k, a, mp, mn))

print()
print('=== 上升时间分布（用户强调的物理特征）===')
v = np.array([f['rise_ms'] for f in F])
print('  击球本体: p10 %.0f  中位 %.0f  p90 %.0f ms'
      % (np.percentile(v[mask], 10), np.median(v[mask]), np.percentile(v[mask], 90)))
print('  其他候选: p10 %.0f  中位 %.0f  p90 %.0f ms'
      % (np.percentile(v[~mask], 10), np.median(v[~mask]), np.percentile(v[~mask], 90)))
for thr in (10, 15, 20, 25, 30):
    tp = int((v[mask] <= thr).sum()); fp = int((v[~mask] <= thr).sum())
    print('    rise_ms <= %2d : 击球命中 %2d/45 (%.0f%%)  误纳 %4d' % (thr, tp, 100 * tp / 45, fp))

np.savez('sig/candfeat.npz', t=T, mask=mask,
         **{k: np.array([f[k] for f in F]) for k in
            ('dmax', 'dmean', 'centroid', 'flat', 'hf', 'lf', 'rise_ms', 'dur_ms', 'sharp', 'level', 'env_peak')},
         bands=np.array([f['bands'] for f in F]))
