# -*- coding: utf-8 -*-
"""阶段 M：最终评估框架。

评估口径严格对齐用户要求：
  - 检测率：人标击球中，检测到（±tol 内有事件）的比例
  - 误报：干净段 175s 内，被判为击球但既不是人标击球、也不是人标落地的次数
  - 目标：检测率 >99%（除发球），误报 <1%

特征：物理量纲（能量占比 / dB / ms），不用任何画面信息。
"""
import json
import numpy as np
import vp_evt as E
import vp_imp as IM
import vp_short as SH

SR = 48000
CLEAN_END = 175.0


def load_labels():
    st = json.load(open('app_state.json', encoding='utf-8'))
    KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
    d = st[KEY]
    H = np.array(sorted(float(v) for v in d['hits']))
    L = np.array(sorted(float(v) for v in d['landings']))
    M = np.array(sorted(float(a) for a, b in d['manual']))
    return H[H < CLEAN_END], L[L < CLEAN_END], M[M < CLEAN_END]


def serve_mask(H, M, tol=1.2):
    """每个回合的第一拍 = 发球（用户说发球声很轻、难以识别，评测时排除）。"""
    out = np.zeros(len(H), bool)
    for h in H:
        # 回合起点之后 1.2s 内、且是第一拍
        near = M[(M >= h - 1.2) & (M <= h + 0.05)]
        if len(near):
            # 该拍是否就是这个回合的第一拍
            idx = np.argmin(np.abs(H - h))
            first = H[M.searchsorted(near[-1])] if M.searchsorted(near[-1]) < len(H) else None
            if first is not None and abs(first - h) < 1e-6:
                out[idx] = True
    return out


class Bank:
    """预计算频带矩阵 + 事件特征。"""

    def __init__(self, wav):
        self.x, self.sr = E.read_wav(wav)
        self.f, self.S = SH.band_power(self.x, self.sr)
        self.bands = SH.hf_bands(self.f)
        self.hop_ms = SH.HOP / self.sr * 1000.0

    def feats(self, t0):
        return SH.short_win_feats(self.x, self.sr, t0, self.f, self.S)

    def cand(self, k=1.6, gap_ms=70):
        L, hop = IM.logmel(self.x, self.sr)
        flux = IM.spectral_flux(L)
        peaks, _ = IM.peak_pick(flux, hop, self.sr, k=k, bg_ms=260, min_gap_ms=gap_ms)
        return (peaks * hop + IM.NFFT / 2) / self.sr


def evaluate(cands, feats, H, L, tol=0.12, verbose=True):
    """返回 (检测率, 误报数, 命中列表)。"""
    T = np.array([c['t'] for c in feats])
    if not len(T):
        return 0.0, 10 ** 9, []
    matched = set()
    for h in H:
        i = int(np.argmin(np.abs(T - h)))
        if abs(T[i] - h) <= tol:
            matched.add(i)
    # 落地占用
    land_i = set()
    for l in L:
        i = int(np.argmin(np.abs(T - l)))
        if abs(T[i] - l) <= tol:
            land_i.add(i)
    fp = []
    for i, c in enumerate(feats):
        if i in matched or i in land_i:
            continue
        fp.append(c)
    rec = len(matched) / max(len(H), 1)
    return rec, len(fp), matched, land_i, fp
