# -*- coding: utf-8 -*-
"""缺口分段扫描 vs 旧的一次性扫描 —— 机标质量有没有变差。

对比三条路径在 annot.mp4 上的产出（用人标做同一把尺子量）：
  A. 旧：DetectJob(path, 0, dur)              —— 一遍扫到底
  B. 新：DetectJob(path, segs, segments=segs) —— 缺口调度切出来的分段（带 2s 余量）
  C. 旧：DetectJob(path, 300, dur)            —— 从中间起扫（内部两遍，无余量）

跑法：venv/Scripts/python.exe _t_quality.py
"""
import os
import sys
import threading
import time
import types

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import gapfill
import rally_stream
import eval_hits

VID = os.path.join(ROOT, 'annot.mp4')
DUR = 600.63
STATE = {'auto': [], 'auto_hits': [], 'detectedUntil': 0, 'coverage': []}

stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: STATE
stub.save_state = lambda: None
stub.merge_signal_track = lambda *a, **k: None
sys.modules['app_server'] = stub


def run(job, label):
    t0 = time.time()
    job.start()
    job.join(900)
    print('  %s 用时 %.1fs  击球 %d  回合 %d'
          % (label, time.time() - t0, len(STATE['auto_hits']), len(STATE['auto'])))
    return ([round(float(h[0]), 2) for h in STATE['auto_hits']],
            [(round(g['start'], 2), round(g['end'], 2)) for g in STATE['auto']],
            list(STATE.get('coverage') or []))


def compare(hits_a, hits_b, tol=0.05):
    """两串击球时刻的匹配率（±tol 算同一拍）。"""
    used = [False] * len(hits_b)
    same = 0
    for t in hits_a:
        for i, b in enumerate(hits_b):
            if not used[i] and abs(t - b) <= tol:
                used[i] = True
                same += 1
                break
    return same


def main():
    # 人标（尺子）：用真实 app_state.json 里的人工标记
    H, R, _, _ = eval_hits.load(os.path.join(ROOT, 'app_state.json'))
    print('人工基准：%d 拍 / %d 回合\n' % (len(H), len(R)))

    res = {}
    print('[A] 旧路径：一次性扫完整片')
    STATE.update({'auto': [], 'auto_hits': [], 'detectedUntil': 0, 'coverage': []})
    res['A'] = run(rally_stream.DetectJob(VID, 0.0, DUR), 'A')

    print('\n[B] 新路径：缺口调度切出来的分段（播放头在 300s，带 2s 余量）')
    STATE.update({'auto': [], 'auto_hits': [], 'detectedUntil': 0, 'coverage': []})
    segs = gapfill.split_for_playhead((0.0, DUR), 300.0, 2.0, DUR)
    print('  扫描段：%s' % segs)
    jb = rally_stream.DetectJob(VID, segs[0][0], segs[-1][1], segments=segs)
    res['B'] = run(jb, 'B')

    print('\n[D] 新路径：同样的分段，但不带余量')
    STATE.update({'auto': [], 'auto_hits': [], 'detectedUntil': 0, 'coverage': []})
    segs0 = gapfill.split_for_playhead((0.0, DUR), 300.0, 0.0, DUR)
    print('  扫描段：%s' % segs0)
    jd = rally_stream.DetectJob(VID, segs0[0][0], segs0[-1][1], segments=segs0)
    res['D'] = run(jd, 'D')

    print('\n[C] 旧路径：从 300s 起扫（内部两遍 [300,尾] + [0,300]，无余量）')
    STATE.update({'auto': [], 'auto_hits': [], 'detectedUntil': 0, 'coverage': []})
    res['C'] = run(rally_stream.DetectJob(VID, 300.0, DUR), 'C')

    print('\n===== 用人标量一遍 =====')
    for tag in ('A', 'B', 'C', 'D'):
        hits, sg, cov = res[tag]
        eval_hits.report(H, R, hits, sg, tag)
        print('  覆盖账本：%s   剩余缺口：%s'
              % (cov, gapfill.gaps(cov, DUR)))
        print()

    print('===== 击球逐拍对比 =====')
    for tag in ('B', 'C', 'D'):
        same = compare(res['A'][0], res[tag][0], 0.35)
        print('  %s vs A：±0.35s 匹配 %d / %d（%.1f%%）'
              % (tag, same, len(res['A'][0]), 100.0 * same / max(1, len(res['A'][0]))))
    same = compare(res['B'][0], res['C'][0], 0.35)
    print('  B vs C：±0.35s 匹配 %d / %d（%.1f%%）'
          % (same, len(res['C'][0]), 100.0 * same / max(1, len(res['C'][0]))))
    same = compare(res['D'][0], res['C'][0], 0.35)
    print('  D vs C：±0.35s 匹配 %d / %d（%.1f%%）'
          % (same, len(res['C'][0]), 100.0 * same / max(1, len(res['C'][0]))))

    # 关键判据：新路径不能比旧路径差
    def f1(sg):
        h, m, ms, f = eval_hits.eval_rally(R, sg)
        return 2 * h / max(1, 2 * h + m + ms + f), h, m, ms, f

    fs = {k: f1(res[k][1]) for k in ('A', 'B', 'C', 'D')}
    print('\n  回合 F1：A %.2f   B(新分段+余量) %.2f   C(旧两遍) %.2f   D(新分段无余量) %.2f'
          % (fs['A'][0], fs['B'][0], fs['C'][0], fs['D'][0]))
    best_new = max(fs['B'][0], fs['D'][0])
    ok = best_new >= fs['C'][0] - 0.02
    print('\n结论：%s' % ('新分段扫描没有比旧路径差' if ok else '★ 新路径比旧路径差，要查'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
