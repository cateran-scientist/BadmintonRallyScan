# -*- coding: utf-8 -*-
"""在整片上试「声纹」门控：只看形状（衰减/高频占比/包络宽度），不看绝对响度

对每个检测到的击球点算 lvl、d80、r_hi、width，按不同判据过滤后，看
  * 人工标注的 39 个回合里，还剩几个仍能成回合（≥2 拍）
  * 28 个自动检测段里，有几个会彻底消失
"""
import json
import os

import numpy as np

from _voicesig import Sig, near, spectrum, CACHE, load_audio

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(ROOT, 'app_state.json')


def main():
    path = r'P:\tracknet\annot.mp4'
    st = json.load(open(STATE, encoding='utf-8'))
    ent = next(v for k, v in st.items()
               if isinstance(v, dict) and os.path.normcase(v.get('path', '')) == os.path.normcase(path))
    manual = ent['manual']
    segs = ent['auto']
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
        rows.append((t, f))

    def rally_alive(hits, a, b):
        return sum(1 for t, _ in hits if a <= t <= b) >= 2

    gates = [
        ('无门控', lambda f: True),
        ('d80<=0.20', lambda f: f['d80'] <= 0.20),
        ('d80<=0.14', lambda f: f['d80'] <= 0.14),
        ('d80<=0.10', lambda f: f['d80'] <= 0.10),
        ('r_hi>=0.10', lambda f: f['r_hi'] >= 0.10),
        ('r_hi>=0.20', lambda f: f['r_hi'] >= 0.20),
        ('centroid>=1500', lambda f: f['centroid'] >= 1500),
        ('width<=16ms', lambda f: f['width'] <= 16),
        ('d80<=0.14 或 lvl>=0', lambda f: f['d80'] <= 0.14 or f['lvl'] >= 0),
        ('d80<=0.20 且 r_hi>=0.10', lambda f: f['d80'] <= 0.20 and f['r_hi'] >= 0.10),
        ('d80<=0.14 且 r_hi>=0.10', lambda f: f['d80'] <= 0.14 and f['r_hi'] >= 0.10),
        ('d80<=0.10 且 r_hi>=0.10', lambda f: f['d80'] <= 0.10 and f['r_hi'] >= 0.10),
    ]
    print('%-26s %12s %10s %10s' % ('判据', '保住回合', '消失段', '剩余击球'))
    for name, fn in gates:
        h = [(t, f) for t, f in rows if fn(f)]
        alive = sum(1 for a, b in manual if rally_alive(h, a, b))
        gone = [g for g in segs if not rally_alive(h, g['start'], g['end'])]
        print('%-26s %7d/%-2d %10d %10d' % (name, alive, len(manual), len(gone), len(h)))
        if name == 'd80<=0.14 且 r_hi>=0.10':
            print('   会消失的段:', [(round(g['start'], 1), round(g['end'], 1)) for g in gone])


if __name__ == '__main__':
    main()
