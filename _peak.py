# -*- coding: utf-8 -*-
"""用"击球附近运动峰值"区分真实击球与噪声"""
import numpy as np
import _v7 as V

mt, ma = V.S['mt'], V.S['ma']
M = V.M


def peak(t, span=0.6):
    i0 = int(np.searchsorted(mt, t - span))
    i1 = int(np.searchsorted(mt, t + span, side='right'))
    return float(ma[i0:i1].max()) if i1 > i0 else 0.0


def mean(t, span=0.6):
    i0 = int(np.searchsorted(mt, t - span))
    i1 = int(np.searchsorted(mt, t + span, side='right'))
    return float(ma[i0:i1].mean()) if i1 > i0 else 0.0


ins, out = [], []
for t, s in V.HITS:
    isin = any(a - 0.5 <= t <= b + 0.5 for a, b in M)
    (ins if isin else out).append((t, s, peak(t), mean(t)))
pin = np.array([x[2] for x in ins])
pout = np.array([x[2] for x in out])
sin = np.array([x[1] for x in ins])
sout = np.array([x[1] for x in out])
print('回合内击球 %d：peak p05=%.3f p10=%.3f p25=%.3f p50=%.3f' % (
    len(pin), *[np.percentile(pin, p) for p in (5, 10, 25, 50)]))
print('回合外击球 %d：peak p50=%.3f p75=%.3f p90=%.3f p95=%.3f' % (
    len(pout), *[np.percentile(pout, p) for p in (50, 75, 90, 95)]))
for thr in (0.040, 0.045, 0.050, 0.055, 0.060):
    print(' peak>=%.3f  回合内保留 %.0f%%  回合外通过 %.0f%%' % (
        thr, 100 * (pin >= thr).mean(), 100 * (pout >= thr).mean()))
print('强度：回合内 p10=%.2f 回合外 p50=%.2f p75=%.2f' % (
    np.percentile(sin, 10), np.percentile(sout, 50), np.percentile(sout, 75)))
