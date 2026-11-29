# -*- coding: utf-8 -*-
"""在代理标注上找「响度 + 衰减形状」的二维判据，看能不能真正把邻场击球摘出去

标签：自动检测击球落在人工回合内 = 正；落在回合外 = 负（多数是邻场击球/杂音）
输出：负样本按响度排序的明细、二维网格最优阈值、以及几条候选判据
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _voicesig import Sig, near, FPS, HOP, load_audio, spectrum, CACHE, SR   # noqa

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, 'app_state.json')


def main():
    path = r'P:\tracknet\annot.mp4'
    st = json.load(open(STATE, encoding='utf-8'))
    ent = next(v for k, v in st.items()
               if isinstance(v, dict) and os.path.normcase(v.get('path', '')) == os.path.normcase(path))
    manual = ent['manual']
    ah = sorted([h[0] if isinstance(h, list) else h for h in ent['auto_hits']])

    x = load_audio(path)
    spec = np.load(CACHE) if os.path.exists(CACHE) else spectrum(x)
    S = Sig(spec, x)
    score = S.onset()

    rows = []
    for t in ah:
        k = near(score, t)
        if k is None:
            continue
        f = S.feats(k)
        inside = any(a - 0.2 <= t <= b + 0.2 for a, b in manual)
        rows.append((t, inside, f))

    pos = [f for t, i, f in rows if i]
    neg = [(t, f) for t, i, f in rows if not i]
    print('正 %d 负 %d' % (len(pos), len(neg)))

    print('\n回合外击球明细（按响度降序，前 25）：')
    print('%8s %8s %7s %7s %6s %6s %6s' % ('t', 'lvl', 'd80', 'r_hi', 'width', 'cent', 'pre'))
    for t, f in sorted(neg, key=lambda x: -x[1]['lvl'])[:25]:
        print('%8.2f %8.2f %7.3f %7.3f %6.0f %6.0f %6.2f'
              % (t, f['lvl'], f['d80'], f['r_hi'], f['width'], f['centroid'], f['pre']))

    print('\n正样本（按响度降序，前 10）：')
    for f in sorted(pos, key=lambda x: -x['lvl'])[:10]:
        print('    lvl %6.2f d80 %5.3f r_hi %5.3f width %4.0f' % (f['lvl'], f['d80'], f['r_hi'], f['width']))

    # 二维网格：lvl 下限 × d80 上限
    print('\n二维判据网格（保留率 / 通过率 / Youden）：')
    best = []
    for lo in [-16, -14, -12, -10, -9, -8, -7, -6, -5]:
        for d8 in [0.10, 0.14, 0.18, 0.22, 0.30, 1.0]:
            tp = sum(1 for f in pos if f['lvl'] >= lo and f['d80'] <= d8)
            fp = sum(1 for _, f in neg if f['lvl'] >= lo and f['d80'] <= d8)
            j = tp / len(pos) - fp / len(neg)
            best.append((j, lo, d8, tp / len(pos), fp / len(neg)))
    for j, lo, d8, tr, fr in sorted(best, reverse=True)[:10]:
        print('  lvl>=%5.1f 且 d80<=%.2f → 正 %3.0f%% 负 %3.0f%%  J=%.3f'
              % (lo, d8, tr * 100, fr * 100, j))

    # 单看响度
    print('\n只用一个响度门槛：')
    for lo in [-20, -16, -14, -12, -11, -10, -9, -8, -6]:
        tp = sum(1 for f in pos if f['lvl'] >= lo) / len(pos)
        fp = sum(1 for _, f in neg if f['lvl'] >= lo) / len(neg)
        print('  lvl>=%5.1f → 正 %3.0f%% 负 %3.0f%%  J=%.3f' % (lo, tp * 100, fp * 100, tp - fp))


if __name__ == '__main__':
    main()
