# -*- coding: utf-8 -*-
"""声纹学习：用人工标记的击球点，提取音频特征，寻找能把「真击球」和「杂音/邻场击球」分开的判据

用法
----
    venv/Scripts/python.exe _voicesig.py [视频路径] [模式]

模式（三选一，默认有 hits 就用 hits）
    （默认）  用界面上「标记击球」记下的 hits 当正样本
    --boot    没有 hits 时，用人工回合内最强的音频起音当正样本（只用来跑通流程）
    --auto    没有 hits 时，用自动检测的击球点做代理标注：
              落在人工回合内的当正样本，落在人工回合外的当负样本（这些多是邻场击球/杂音）

负样本 = 检测器的击球候选里、离任何正样本都 > 0.5s 的那些。
输出：每个特征的正/负中位数与 AUC，几组候选判据的保留率，以及可选的两特征散点。
"""
import json
import os
import subprocess
import sys

import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
SR = 16000
WIN = 256           # 16ms
HOP = 64            # 4ms
FPS = SR / HOP      # 250 帧/秒
ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, 'app_state.json')
CACHE = os.path.join(ROOT, 'sig', 'voicesig_spec.npy')

BANDS = [(900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)]
KEYS = ['low', 'mid', 'hi', 'vhi', 'r_hi', 'r_vhi', 'r_low', 'centroid', 'rolloff',
        'flat', 'pre', 'd40', 'd80', 'width', 'zcr', 'lvl']


def load_audio(path):
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', path,
           '-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float32)


def spectrum(x):
    n = 1 + (len(x) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(WIN).astype(np.float32)
    return np.abs(np.fft.rfft(fr, axis=1)).astype(np.float32)   # (n, 129)


def band_energy(spec, lo, hi):
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    m = (f >= lo) & (f < hi)
    return (spec[:, m] ** 2).sum(axis=1)


class Sig:
    """把整段频谱和 4 个频段能量一次算好，后面逐点取特征就是 O(1)"""

    def __init__(self, spec, x):
        self.spec = spec
        self.x = x
        self.be = [band_energy(spec, lo, hi) for lo, hi in BANDS]
        self.env = sum(self.be)            # 900-6800 连续四段，合起来就是总能量
        self.f = np.fft.rfftfreq(WIN, 1.0 / SR)
        self.n = spec.shape[0]

    def onset(self):
        """相对局部背景（前 100ms 中位数）的抬升，和检测器里的 rise 同思路"""
        from numpy.lib.stride_tricks import sliding_window_view
        k = 25
        pad = np.concatenate([np.zeros(k, np.float32), self.env])
        bg = np.median(sliding_window_view(pad, k)[:self.n], axis=1)
        return self.env / (bg + 1e-6)

    def feats(self, k):
        spec, env = self.spec, self.env
        f = self.f
        s = spec[max(0, k - 1):k + 2].mean(axis=0)
        tot = float((s ** 2).sum()) + 1e-12
        be = [float(a[max(0, k - 1):k + 2].mean()) for a in self.be]
        e_low, e_mid, e_hi, e_vhi = be
        p = (s ** 2) / tot
        centroid = float((f * p).sum())
        rolloff = float(f[min(len(f) - 1, np.searchsorted(np.cumsum(p), 0.85))])
        flat = float(np.exp(np.log(s + 1e-9).mean()) / (s.mean() + 1e-9))
        pre = float((env[max(0, k - 20):k].max() if k > 0 else env[k]) / (env[k] + 1e-9))
        d40 = float(env[min(self.n - 1, k + 10)] / (env[k] + 1e-9))
        d80 = float(env[min(self.n - 1, k + 20)] / (env[k] + 1e-9))
        half = env[k] * 0.5
        j = k
        while j < min(self.n - 1, k + 60) and env[j] > half:
            j += 1
        width = (j - k) / FPS * 1000.0
        xa = None
        zcr = 0.0
        try:
            xa = self.x[k * HOP:k * HOP + WIN]
            zcr = float(np.mean(np.abs(np.diff(np.sign(xa))) > 0)) if len(xa) > 1 else 0.0
        except Exception:
            pass
        lvl = float(20 * np.log10(np.sqrt(env[k] / (WIN / 2)) + 1e-9))
        return dict(low=e_low, mid=e_mid, hi=e_hi, vhi=e_vhi,
                    r_hi=(e_hi + e_vhi) / (e_low + e_mid + 1e-9),
                    r_vhi=e_vhi / (e_low + e_mid + e_hi + 1e-9),
                    r_low=e_low / (e_mid + e_hi + e_vhi + 1e-9),
                    centroid=centroid, rolloff=rolloff, flat=flat,
                    pre=pre, d40=d40, d80=d80, width=width, zcr=zcr, lvl=lvl)


def auc(pos, neg):
    """Mann-Whitney U 的 AUC"""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def peaks(score, low=1.0, gap=0.06):
    """局部极大值 + 邻域抑制（取最强），得到「一次声音事件」一个采样点"""
    s = score
    idx = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] >= low))[0] + 1
    order = idx[np.argsort(-s[idx])]
    keep = np.zeros(len(s), bool)
    out = []
    r = int(gap * FPS)
    for i in order:
        i0, i1 = max(0, i - r), min(len(s), i + r + 1)
        if keep[i0:i1].any():
            continue
        keep[i] = True
        out.append(int(i))
    return sorted(out)


def near(score, t, tol=0.09):
    i0 = max(0, int((t - tol) * FPS))
    i1 = min(len(score) - 1, int((t + tol) * FPS))
    if i1 <= i0:
        return None
    return i0 + int(np.argmax(score[i0:i1]))


def logistic_fit(X, y, l2=1.0, iters=400, lr=0.35):
    """纯 numpy 的逻辑回归（梯度下降 + L2），返回 (w, b)"""
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        g = p - y
        w -= lr * (X.T @ g / n + l2 * w / n)
        b -= lr * g.mean()
    return w, b


def loo_auc(X, y):
    """留一交叉验证的 AUC（每个点用其余点训练）"""
    n = len(y)
    p = np.zeros(n)
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        if y[m].min() == y[m].max():
            p[i] = 0.5
            continue
        w, b = logistic_fit(X[m], y[m], iters=250)
        p[i] = 1.0 / (1.0 + np.exp(-np.clip(X[i] @ w + b, -30, 30)))
    return auc(p[y > 0.5], p[y < 0.5]), p


def main():
    path = r'P:\tracknet\annot.mp4'
    mode = 'marks'
    for a in sys.argv[1:]:
        if a == '--boot':
            mode = 'boot'
        elif a == '--auto':
            mode = 'auto'
        elif not a.startswith('--'):
            path = a
    st = json.load(open(STATE, encoding='utf-8'))
    ent = None
    for _, v in st.items():
        if isinstance(v, dict) and os.path.normcase(v.get('path', '')) == os.path.normcase(path):
            ent = v
            break
    if ent is None:
        print('状态里没有这个视频')
        return
    marks = sorted(ent.get('hits') or [])
    neg_marks = sorted(ent.get('neg_hits') or [])
    manual = ent.get('manual') or []
    auto_hits = sorted([h[0] if isinstance(h, list) else h for h in (ent.get('auto_hits') or [])])
    if marks:
        mode = 'marks'

    print('音频解码…')
    x = load_audio(path)
    dur = len(x) / SR
    print('  样本 %.1fs' % dur)
    if os.path.exists(CACHE):
        spec = np.load(CACHE)
        if spec.shape[0] * HOP > len(x) - WIN:
            spec = None
    else:
        spec = None
    if spec is None:
        spec = spectrum(x)
        np.save(CACHE, spec)
    S = Sig(spec, x)
    score = S.onset()

    if mode == 'marks':
        pos_t = [t for t in marks]
        print('人工标记击球 %d 个' % len(pos_t))
    elif mode == 'auto':
        if not auto_hits:
            print('状态里没有 auto_hits，先跑一次自动检测，或用 --boot')
            return
        pos_t = [t for t in auto_hits if any(a - 0.2 <= t <= b + 0.2 for a, b in manual)]
        neg_hi = [t for t in auto_hits if not any(a - 0.2 <= t <= b + 0.2 for a, b in manual)]
        print('代理标注：回合内击球 %d 个（正），回合外击球 %d 个（负）' % (len(pos_t), len(neg_hi)))
    else:
        cand = peaks(score, 2.0, 0.20)
        pos_t, used = [], []
        for a, b in manual:
            got = 0
            for i in sorted(cand, key=lambda i: -score[i]):
                t = i / FPS
                if a + 0.3 <= t <= b - 0.3 and all(abs(t - u) > 0.35 for u in used):
                    used.append(t)
                    pos_t.append(t)
                    got += 1
                    if got >= 8:
                        break
        print('引导模式：从人工回合里取 %d 个强起音当正样本' % len(pos_t))

    if not pos_t:
        print('没有正样本：先到界面里用「标记击球」标一些（或按 H 键），再跑本脚本')
        return

    P = [(near(score, t), t) for t in pos_t]
    P = [(k, t) for k, t in P if k is not None]
    fp = [S.feats(k) for k, _ in P]

    if mode == 'auto':
        fn = [S.feats(near(score, t)) for t in neg_hi if near(score, t) is not None]
    elif neg_marks:
        # 人工标出的干扰点（邻场击球/说话/脚步）—— 最干净的负样本
        fn = [S.feats(k) for k in (near(score, t) for t in neg_marks) if k is not None]
        print('人工标记干扰 %d 个（负样本）' % len(fn))
    else:
        fn = []
        for i in peaks(score, 1.0, 0.08):
            t = i / FPS
            if any(abs(t - p) <= 0.5 for p in pos_t):
                continue
            fn.append(S.feats(i))

    print('正样本 %d，负样本 %d' % (len(fp), len(fn)))
    print('\n%-9s %11s %11s %7s' % ('特征', '正样本中位', '负样本中位', 'AUC'))
    rows = []
    for k in KEYS:
        a = np.array([f[k] for f in fp])
        b = np.array([f[k] for f in fn]) if fn else np.array([np.nan])
        au = auc(a, b)
        rows.append((abs(au - 0.5), k, float(np.median(a)), float(np.median(b)), au))
    for _, k, ma, mb, au in sorted(rows, reverse=True):
        print('%-9s %11.3f %11.3f %7.3f' % (k, ma, mb, au))

    if not fn:
        return
    print('\n候选判据（正样本保留率 / 负样本通过率）：')
    tests = [
        ('r_hi >= %.2f' % np.median([f['r_hi'] for f in fp]),
         lambda f, th=np.median([f['r_hi'] for f in fp]): f['r_hi'] >= th),
        ('centroid >= %.0f' % np.median([f['centroid'] for f in fp]),
         lambda f, th=np.median([f['centroid'] for f in fp]): f['centroid'] >= th),
        ('r_hi>=0.5 且 centroid>=3000', lambda f: f['r_hi'] >= 0.5 and f['centroid'] >= 3000),
        ('pre<=0.55 且 r_hi>=0.45', lambda f: f['pre'] <= 0.55 and f['r_hi'] >= 0.45),
        ('width<=40ms 且 r_hi>=0.45', lambda f: f['width'] <= 40 and f['r_hi'] >= 0.45),
    ]
    for name, fn_ in tests:
        tp = sum(1 for f in fp if fn_(f))
        fpn = sum(1 for f in fn if fn_(f))
        print('  %-26s 正 %3d/%d=%3.0f%%   负 %3d/%d=%3.0f%%'
              % (name, tp, len(fp), tp / len(fp) * 100, fpn, len(fn), fpn / max(1, len(fn)) * 100))

    np.save(os.path.join(ROOT, 'sig', 'voicesig_pos.npy'),
            np.array([[f[k] for k in KEYS] for f in fp], np.float32))
    np.save(os.path.join(ROOT, 'sig', 'voicesig_neg.npy'),
            np.array([[f[k] for k in KEYS] for f in fn], np.float32))

    # ---- 学一个线性声纹模型（需要至少 6 正 6 负才靠谱）----
    if len(fp) >= 6 and len(fn) >= 6:
        X = np.array([[f[k] for k in KEYS] for f in fp + fn], float)
        y = np.r_[np.ones(len(fp)), np.zeros(len(fn))]
        # 偏态特征先取 log 再标准化（能量/比值的跨度是指数级的）
        log_keys = ['low', 'mid', 'hi', 'vhi', 'r_hi', 'r_vhi', 'r_low', 'lvl']
        Z = np.zeros_like(X)
        mu = np.zeros(X.shape[1])
        sd = np.zeros(X.shape[1])
        for j, k in enumerate(KEYS):
            v = np.log(np.maximum(X[:, j], 1e-3)) if k in log_keys else X[:, j]
            mu[j], sd[j] = v.mean(), v.std() + 1e-9
            Z[:, j] = (v - mu[j]) / sd[j]
        a, p = loo_auc(Z, y)
        print('\n声纹模型（逻辑回归，%d 维）留一交叉验证 AUC = %.3f' % (Z.shape[1], a))
        thr = 0.5
        tp = (p[y > .5] >= thr).mean()
        fpr = (p[y < .5] >= thr).mean()
        print('  阈值 0.5：正样本保留 %.0f%%，负样本误通过 %.0f%%' % (tp * 100, fpr * 100))
        w, b = logistic_fit(Z, y, iters=800)
        order = np.argsort(-np.abs(w))
        print('  权重最大的特征：')
        for j in order[:6]:
            print('    %-9s %+6.2f' % (KEYS[j], w[j]))
        json.dump(dict(keys=KEYS, mu=mu.tolist(), sd=sd.tolist(), log_keys=log_keys,
                       w=w.tolist(), b=float(b), auc=float(a)),
                  open(os.path.join(ROOT, 'sig', 'voiceprint.json'), 'w'), ensure_ascii=False, indent=1)
        print('  已保存 sig/voiceprint.json')
    print('\n已保存 sig/voicesig_pos.npy / voicesig_neg.npy（列顺序同上表）')


if __name__ == '__main__':
    main()
