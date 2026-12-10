# -*- coding: utf-8 -*-
"""列出 labels/ 下每份人标文件的号数、段数、帧数、保存时间。"""
import glob
import json
import os
import time

D = r'P:\tracknet\labels'
for p in sorted(glob.glob(os.path.join(D, 'identity_labels_*'))):
    st = os.stat(p)
    try:
        with open(p, encoding='utf-8') as f:
            j = json.load(f)
    except Exception as e:
        print('%-52s 读不出：%s' % (os.path.basename(p), e))
        continue
    d = j.get('data') or {}
    a = d.get('assign')
    if not isinstance(a, dict):
        print('%-52s 不是人标结构（顶层键 %s）' % (os.path.basename(p), list(j.keys())[:6]))
        continue
    nid = len(a)
    nseg = sum(len(v) for v in a.values())
    nfr = sum(int(s['f1']) - int(s['f0']) + 1 for v in a.values() for s in v)
    print('%-52s 号 %-3d 段 %-4d 帧 %-6d saved=%s  mtime=%s'
          % (os.path.basename(p), nid, nseg, nfr, j.get('saved'),
             time.strftime('%m-%d %H:%M:%S', time.localtime(st.st_mtime))))
