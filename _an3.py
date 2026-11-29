# -*- coding: utf-8 -*-
import _v7 as V
import numpy as np

def dump(a, b):
    print('\n--- %.1f ~ %.1f ---' % (a, b))
    for t, s in V.HITS:
        if a <= t <= b:
            print('  %7.2f  strength=%.2f  motion=%.4f  d_prev=%s' % (
                t, s, V.mm(t), ''), end='')
            print()

for a, b in [(236, 262), (355, 381), (438, 446), (548, 562), (48, 58)]:
    dump(a, b)
