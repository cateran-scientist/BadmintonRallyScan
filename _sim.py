# -*- coding: utf-8 -*-
"""用缓存的整片信号离线验证新版判据（不写 state）"""
import json
import pickle

import numpy as np

import rally_stream as RS


class FakeJob(RS.DetectJob):
    def _publish(self):
        pass

    def __init__(self, path, t0, t1):
        super().__init__(path, t0, t1)


def run(t0=0.0, t1=600.633):
    d = pickle.load(open(r'sig/stream_signals.pkl', 'rb'))
    job = FakeJob('x.mp4', t0, t1)
    raw = d['raw']
    i0 = int(round(t0 * RS.FPS))
    job.raw_act = [float(x) for x in raw[i0:]]
    job.rises = [(float(r[0]), float(r[1]), float(r[2])) for r in d['rises'] if r[0] >= t0]
    job.rise_done = len(job.rises)
    job.levels = []
    job.video_t = t1
    job._recalc()
    return job


def manual_now():
    d = json.load(open('app_state.json', encoding='utf-8'))
    k = [x for x in d if isinstance(d[x], dict)][0]
    return sorted([tuple(x) for x in d[k]['manual']])


def ov(a, b, c, e):
    return max(0.0, min(b, e) - max(a, c))


def report(M, segs):
    hits = 0
    ds, de = [], []
    for s, e in M:
        dur = e - s
        ovs = [ov(s, e, g['start'], g['end']) for g in segs]
        b = max(ovs, default=0)
        if b >= max(0.6, 0.35 * dur):
            hits += 1
            g = segs[int(np.argmax(ovs))]
            ds.append(g['start'] - s)
            de.append(g['end'] - e)
    used = set()
    for s, e in M:
        dur = e - s
        ovs = [ov(s, e, g['start'], g['end']) for g in segs]
        if max(ovs, default=0) >= max(0.6, 0.35 * dur) or sum(ovs) / dur >= 0.6:
            used.add(int(np.argmax(ovs)))
    fp = [i for i in range(len(segs)) if i not in used]
    pred = sum(g['end'] - g['start'] for g in segs)
    covered = sum(sum(ov(g['start'], g['end'], s, e) for s, e in M) for g in segs)
    ds, de = np.array(ds), np.array(de)
    print('rec %d/%d  prec %.2f  段数 %d 未匹配 %d (%.1fs)  |ds| %.2f |de| %.2f  ds %+.2f de %+.2f'
          % (hits, len(M), covered / max(1e-6, pred), len(segs), len(fp),
             sum(segs[i]['end'] - segs[i]['start'] for i in fp),
             np.abs(ds).mean(), np.abs(de).mean(), ds.mean(), de.mean()))
    return segs


if __name__ == '__main__':
    M = manual_now()
    job = run()
    print('击球点 %d，强击球 %d' % (len(job.rises), len(job._valid)))
    report(M, job.segments)
    print('\n段明细（人工 vs 自动）：')
    for i, (s, e) in enumerate(M, 1):
        ovs = [ov(s, e, g['start'], g['end']) for g in job.segments]
        if not ovs:
            print('%3d %7.2f-%7.2f  --' % (i, s, e))
            continue
        g = job.segments[int(np.argmax(ovs))]
        print('%3d %7.2f-%7.2f  %7.2f-%7.2f  ds%+6.2f de%+6.2f  ov%5.2f'
              % (i, s, e, g['start'], g['end'], g['start'] - s, g['end'] - e, max(ovs)))
