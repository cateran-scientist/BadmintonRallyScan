# -*- coding: utf-8 -*-
"""用整个视频跑一遍流式检测，导出信号与结果，便于和人工标注对比/调参。"""
import json
import os
import pickle
import sys
import time

import numpy as np

import app_server
import rally_stream as RS

app_server.save_state = lambda: None      # 别覆盖 app_state.json

CSV = r'P:\tracknet\sig\manual.csv'
VIDEO = r'P:\tracknet\annot.mp4'
SIG = r'P:\tracknet\sig\stream_signals.pkl'


def load_manual():
    import csv
    return [(float(r['start_s']), float(r['end_s'])) for r in
            csv.DictReader(open(CSV, encoding='utf-8-sig'))]


def ov(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def evaluate(manual, segs, verbose=False, tag=''):
    hits = 0
    rows = []
    for s, e in manual:
        dur = e - s
        ovs = [ov(s, e, g['start'], g['end']) for g in segs]
        best = max(ovs, default=0)
        ok = best >= max(0.6, 0.35 * dur)
        rows.append((s, e, dur, ok, best))
        hits += ok
    used = set()
    for s, e in manual:
        dur = e - s
        ovs = [ov(s, e, g['start'], g['end']) for g in segs]
        if max(ovs, default=0) >= max(0.6, 0.35 * dur) or sum(ovs) / dur >= 0.6:
            used.add(int(max(range(len(segs)), key=lambda i: ovs[i])))
    fp = [i for i in range(len(segs)) if i not in used]
    covered = sum(sum(ov(g['start'], g['end'], s, e) for s, e in manual) for g in segs)
    pred = sum(g['end'] - g['start'] for g in segs)
    if verbose:
        for s, e, dur, ok, best in rows:
            print('   %s %6.2f-%6.2f (%5.1fs) best=%.2f' % ('OK  ' if ok else 'MISS', s, e, dur, best))
    print('[%s] 检测率 %d/%d  段数 %d  未匹配 %d (%.0fs)  精度 %.0f%%' % (
        tag, hits, len(manual), len(segs), len(fp),
        sum(segs[i]['end'] - segs[i]['start'] for i in fp),
        100 * covered / max(1e-6, pred)))
    return hits, len(manual)


def main():
    dur = app_server.probe(VIDEO)['duration']
    print('视频时长 %.2fs' % dur)
    job = RS.DetectJob(VIDEO, 0.0, dur)
    job.start()
    t0 = time.time()
    while job.is_alive() or not job._finished:
        time.sleep(1.0)
        if time.time() - t0 > 900:
            print('超时'); job.kill(); break
    print('耗时 %.1fs  错误=%s  段数=%d' % (time.time() - t0, job.error, len(job.segments)))
    manual = load_manual()
    segs = [dict(g) for g in job.segments]
    evaluate(manual, segs, verbose=True, tag='流式全片')

    with open(SIG, 'wb') as f:
        pickle.dump(dict(
            t0=job.t0, t1=job.t1,
            levels=np.array(job.levels, dtype=object),
            rises=np.array(job.rises),
            raw=np.array(job.raw_act),
            segments=segs,
        ), f)
    print('信号已存', SIG)

    with open(r'P:\tracknet\sig\stream_segments.json', 'w', encoding='utf-8') as f:
        json.dump(segs, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
