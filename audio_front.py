# -*- coding: utf-8 -*-
"""音频前端改造的离线标定台。

背景（改进机标算法.md §2.8 / §3.1）
    现有检测器 rise = sorted(4 频段抬升)[1]，即取「第 2 小」= 用最差的频段判定，
    90 拍只有 63% 过 7dB 门。声纹分析结论：击球声短、亮、高频，
    「第 2 大」86%、「最大」98%。本脚本在缓存的全片频谱上做参数标定，
    找出能在 90 拍上 coverage >= 95% 的候选规则，并顺手验证方案 B（谱形相似度）。

用法
    venv/Scripts/python.exe audio_front.py          # 全部标定
    venv/Scripts/python.exe audio_front.py --apply  # 只打印推荐参数

输出
    sig/audio_front.json  推荐参数 + 谱形模板（给 rally_stream 用）
"""
import json
import os
import sys

import numpy as np

import _t_paths as TP

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, 'app_state.json')          # 会话状态留在程序目录
SPEC = str(TP.PROJ_DIR / 'exp' / 'vp5_spec.npy')
OUT = str(TP.out('audio_front.json'))

SR, WIN, HOP = 16000, 384, 160
FP = SR / HOP                    # 100 帧/秒
BANDS = [(900, 1900), (1900, 3200), (3200, 4700), (4700, 6800)]
# 1/3 倍频程中心频率（方案 B 谱形模板）
FC = np.array([200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
               2500, 3150, 4000, 5000, 6300, 8000], float)


def load_marks():
    st = json.load(open(STATE, encoding='utf-8'))
    want = os.path.normcase(os.path.abspath(str(TP.VIDEO)))
    ent = [v for v in st.values() if isinstance(v, dict)
           and os.path.normcase(os.path.abspath(v.get('path') or '')) == want][0]
    return np.array(sorted(ent['hits']), float)


def band_levels(spec):
    n = spec.shape[0]
    f = np.fft.rfftfreq(WIN, 1.0 / SR)
    masks = [(f >= a) & (f < b) for a, b in BANDS]
    pw = spec.astype(np.float32) ** 2
    return 10 * np.log10(1 + np.stack([pw[:, m].mean(1) for m in masks], 1)), f, pw


def rises_of(lv):
    """每帧相对前 9 窗中位的抬升——与 rally_stream._compute_rises 严格同口径：
    背景窗 = lv[i-9 : i-2]（跳过最近 2 窗）"""
    n = len(lv)
    out = np.empty_like(lv)
    for i in range(n):
        lo = max(0, i - 9)
        hi = max(lo + 1, i - 2)
        out[i] = lv[i] - np.median(lv[lo:hi], axis=0)
    return out


def events(rise, thr_scale_k, floor, merge=0.21):
    """strength>=1 的帧 → 210ms 内取最强，输出 (t, strength, frame) 事件表"""
    edges = np.arange(0, len(rise), 200)
    local = np.array([np.percentile(rise[max(e - 180, 0):e + 200], 90) for e in edges])
    if len(edges) == 1:
        thr = np.array([max(floor, thr_scale_k * local[0])])
    else:
        thr = np.maximum(floor, thr_scale_k * np.interp(np.arange(len(rise)), edges, local))
    strength = rise / thr
    ks = np.flatnonzero(strength >= 1.0)
    out, last = [], -9.0
    for k in ks:
        t = (k * HOP + WIN / 2) / SR
        if out and t - last < merge:
            if strength[k] > out[-1][1]:
                out[-1] = (t, float(strength[k]), int(k))
        else:
            out.append((t, float(strength[k]), int(k)))
            last = t
    return out


def coverage(evs, marks, lo=-0.55, hi=0.05):
    """事件落在 [m+lo, m+hi]（声音先于按键 ~0.25s）里的标记占比"""
    t = np.array([e[0] for e in evs]) if evs else np.array([])
    hit = 0
    for m in marks:
        if len(t) and np.any((t >= m + lo) & (t <= m + hi)):
            hit += 1
    return hit / len(marks), hit


def coverage_sym(evs, marks, tol=0.40):
    t = np.array([e[0] for e in evs]) if evs else np.array([])
    hit = sum(1 for m in marks if len(t) and np.any(np.abs(t - m) <= tol))
    return hit / len(marks), hit


def density(evs, marks):
    t = np.array([e[0] for e in evs]) if evs else np.array([])
    lo, hi = marks[0] - 1.0, marks[-1] + 1.0
    inmark = ((t >= lo) & (t <= hi)).sum()
    return len(t) / (t[-1] - t[0]) * 60 if len(t) > 1 else 0.0, inmark


def delta_spectrum(pw, f, k, ref=8):
    """k 帧相对前 8 帧（80ms）的 1/3 倍频程增量 dB —— 方案 B 的声纹本体"""
    cur = pw[max(0, k):k + 1].mean(0)
    pre = pw[max(0, k - ref):max(1, k - 2)].mean(0)
    out = []
    for fc in FC:
        m = (f >= fc / 1.122) & (f < fc * 1.122)
        if not m.any():
            out.append(0.0)
            continue
        out.append(10 * np.log10((cur[m].sum() + 1e-9) / (pre[m].sum() + 1e-9)))
    return np.array(out)


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return 0.5
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv), float)
    ranks[order] = np.arange(1, len(allv) + 1)
    rp = ranks[:len(pos)].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    marks = load_marks()
    spec = np.load(SPEC)
    n = spec.shape[0]
    lv, f, pw = band_levels(spec)
    rb = rises_of(lv)                       # (n,4) 各频段抬升
    t_all = (np.arange(n) * HOP + WIN / 2) / SR

    stats = {
        'cur_2nd_small': np.sort(rb, axis=1)[:, 1],
        '2nd_large':     np.sort(rb, axis=1)[:, 2],
        'max':           rb.max(axis=1),
        'hf':            rb[:, 3],
    }

    # ---- 单一统计量的粗标定 ----
    print('== 统计量 × (floor, K) 网格：目标是 90 拍声音窗 [m-0.55, m+0.05] 覆盖 >= 95% ==')
    print('%-14s %5s %5s %7s %7s %7s %7s' % ('stat', 'floor', 'K', '覆盖', '±0.4', '密度', '区间内'))
    best_cfg = None
    for name, rise in stats.items():
        for floor in (3.0, 4.0, 5.0, 6.0, 7.0):
            for K in (1.6, 2.0, 2.4, 2.8, 3.2):
                evs = events(rise, K, floor)
                cov, h = coverage(evs, marks)
                covs, _ = coverage_sym(evs, marks)
                dm, inmark = density(evs, marks)
                tag = ''
                if cov >= 0.95 and (best_cfg is None or inmark < best_cfg[0]):
                    best_cfg = (inmark, name, floor, K, cov)
                    tag = ' *'
                if cov >= 0.93 or tag:
                    print('%-14s %5.1f %5.1f %6.0f%% %6.0f%% %6.1f %7d%s'
                          % (name, floor, K, 100 * cov, 100 * covs, dm, inmark, tag))
    print('\n候选最省的达标配置：', best_cfg if best_cfg else '（没有，需要复合规则）')

    # ---- 复合规则：2nd_large 为主 + 高频门控 ----
    print('\n== 复合规则：2nd_large >= max(floor, K*p90) 且 hf抬升 >= hf_floor ==')
    rise2 = stats['2nd_large']
    risehf = stats['hf']
    results = []
    for floor in (3.0, 4.0, 5.0):
        for K in (1.6, 2.0, 2.4, 2.8):
            for hff in (0.0, 1.5, 2.5, 3.5):
                evs = events(rise2, K, floor)
                evs = [e for e in evs if risehf[e[2]] >= hff]
                cov, h = coverage(evs, marks)
                covs, _ = coverage_sym(evs, marks)
                dm, inmark = density(evs, marks)
                results.append((inmark, floor, K, hff, cov, covs, dm, h))
    results.sort()
    print('%6s %5s %5s %6s %7s %7s %6s %7s' % ('区间内', 'floor', 'K', 'hf_floor', '覆盖', '±0.4', '密度', '命中'))
    for inmark, floor, K, hff, cov, covs, dm, h in results[:14]:
        print('%6d %5.1f %5.1f %6.1f %6.0f%% %6.0f%% %6.1f %6d/90'
              % (inmark, floor, K, hff, 100 * cov, 100 * covs, dm, h))

    # ---- 方案 B：谱形模板 ----
    print('\n== 方案 B：1/3 倍频程瞬态谱模板（相对前 80ms 的增量 dB）==')
    # 模板帧：标记前 0.24s（按键延迟）
    tpl_idx = [max(1, min(n - 2, int((m - 0.24) * FP))) for m in marks]
    D_m = np.array([delta_spectrum(pw, f, k) for k in tpl_idx])
    T = D_m.mean(0)
    Tc = T - T.mean()
    # 全帧增量谱太贵，只在「2nd_large 达标事件」上算
    evs = events(rise2, 2.4, 4.0)
    sim = np.full(len(evs), np.nan)
    for i, (_, _, k) in enumerate(evs):
        d = delta_spectrum(pw, f, int(k))
        d = d - d.mean()
        sim[i] = float(d @ Tc / (np.linalg.norm(d) * np.linalg.norm(Tc) + 1e-9))
    ev_t = np.array([e[0] for e in evs])
    is_tp = np.array([np.any((ev_t >= m - 0.55) & (ev_t <= m + 0.05)) for m in marks]
                     + [False] * 0)
    is_hit = np.array([np.min(np.abs(ev_t - m)) < 0.55 for m in marks])
    # 事件级：有没有标记靠它
    matched = np.zeros(len(evs), bool)
    for m in marks:
        j = np.argmin(np.abs(ev_t - (m - 0.25))) if len(ev_t) else -1
        if j >= 0 and abs(ev_t[j] - (m - 0.25)) < 0.35:
            matched[j] = True
    print('事件 %d，其中匹配标记 %d，不匹配 %d' % (len(evs), matched.sum(), (~matched).sum()))
    print('谱形相似度：匹配中位 %.3f  不匹配中位 %.3f  AUC %.3f'
          % (np.median(sim[matched]), np.median(sim[~matched]),
             auc(sim[matched], sim[~matched])))
    for s_th in (0.0, 0.1, 0.2, 0.3):
        keep = sim >= s_th
        cov, h = coverage([e for e, kk in zip(evs, keep) if kk], marks)
        print('  sim >= %.1f：保留 %3d/%d 事件，覆盖 %2.0f%%（%d/90）'
              % (s_th, keep.sum(), len(evs), 100 * cov, h))

    # ---- 保存推荐配置 ----
    if best_cfg:
        _, name, floor, K, cov = best_cfg
        json.dump(dict(stat=name, floor=float(floor), k=float(K), hf_floor=0.0,
                       merge=0.21, coverage=float(cov),
                       template=T.tolist(), fc=FC.tolist(), win=WIN, hop=HOP, sr=SR),
                  open(OUT, 'w'), ensure_ascii=False, indent=1)
        print('\n已保存 %s' % OUT)


if __name__ == '__main__':
    main()
