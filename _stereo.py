# -*- coding: utf-8 -*-
"""检查立体声左右声道能否区分近场/远场击球"""
import json
import subprocess

import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = r'P:\tracknet\annot.mp4'
HZ = 16000


def load(a, b):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a, '-t', '%.3f' % (b - a),
           '-i', VID, '-vn', '-ac', '2', '-ar', str(HZ), '-f', 's16le', '-']
    p = subprocess.run(cmd, capture_output=True)
    x = np.frombuffer(p.stdout, dtype='<i2').astype(np.float32).reshape(-1, 2)
    return x[:, 0], x[:, 1]


if __name__ == '__main__':
    import sys
    a, b = float(sys.argv[1]), float(sys.argv[2])
    L, R = load(a, b)
    hop = 160
    n = len(L) // hop
    le = np.array([np.sqrt((L[i * hop:(i + 1) * hop] ** 2).mean()) for i in range(n)])
    re = np.array([np.sqrt((R[i * hop:(i + 1) * hop] ** 2).mean()) for i in range(n)])
    st = json.load(open('app_state.json', encoding='utf-8'))
    key = [k for k in st if isinstance(st[k], dict)][0]
    M = [(x[0], x[1]) for x in st[key]['manual']]
    # 击球时刻：用当前 hits
    sys.path.insert(0, r'P:\tracknet')
    import _v7 as V
    ins, out = [], []
    for t, s in V.HITS:
        if not (a <= t <= b):
            continue
        i = int((t - a) * HZ / hop)
        if i < 2 or i >= n - 1:
            continue
        pk_l = le[max(0, i - 1):i + 2].max()
        pk_r = re[max(0, i - 1):i + 2].max()
        isin = any(s0 - 0.5 <= t <= e0 + 0.5 for s0, e0 in M)
        (ins if isin else out).append((pk_l, pk_r, pk_l - pk_r, (pk_l + 1) / (pk_r + 1)))
    for name, arr in (('内', np.array(ins)), ('外', np.array(out))):
        if not len(arr):
            continue
        print('%s n=%d  L p50=%.0f  R p50=%.0f  L-R p50=%+.1f  L/R p50=%.2f' % (
            name, len(arr), np.median(arr[:, 0]), np.median(arr[:, 1]),
            np.median(arr[:, 2]), np.median(arr[:, 3])))
