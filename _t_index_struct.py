# -*- coding: utf-8 -*-
import json
import os

SIG = r'P:\tracknet\sig'
for d in ('idlabel_ylp640_256', 'idlabel_ylp640_256_prev45'):
    p = os.path.join(SIG, d, 'index.json')
    with open(p, encoding='utf-8') as f:
        ix = json.load(f)
    print('=' * 70)
    print(d, 'size=%d' % os.path.getsize(p))
    for k, v in ix.items():
        if isinstance(v, (dict, list)):
            print('  %-12s %s 长度=%d' % (k, type(v).__name__, len(v)))
        else:
            print('  %-12s %r' % (k, v))
    # 找最大的那个容器，打印几项样例
    big = max((k for k, v in ix.items() if isinstance(v, (dict, list))),
              key=lambda k: len(ix[k]))
    v = ix[big]
    print('  最大容器 %s 样例：' % big)
    if isinstance(v, dict):
        for kk in list(v.keys())[:5]:
            print('     %r -> %s' % (kk, str(v[kk])[:160]))
    else:
        for x in v[:5]:
            print('     %s' % str(x)[:160])
