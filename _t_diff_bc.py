# -*- coding: utf-8 -*-
"""只读比对：B（17:39 项目快照）与 C（03:29 副本）里的身份标注差在哪。
段 = 一个追踪号在连续帧上归给同一个人；段数 = 这些段的条数。"""
import json, os

DESK = r'P:\guoxi\SynologyDrive\Desktop'
B = os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj.json.bak_1209_175430')
C = os.path.join(DESK, 'annot_人物标记_只读项目文件.tnproj - 副本.json')


def load(p):
    with open(p, encoding='utf-8') as f:
        j = json.load(f)
    v = (j.get('idlabel') or {}).get('variants', {})
    return v['ylp640_256']['data']


b, c = load(B), load(C)
ab, ac = b['assign'], c['assign']
print('names B:', b.get('names'), ' C:', c.get('names'))
print('B 号=%d 段=%d' % (len(ab), sum(len(v) for v in ab.values())))
print('C 号=%d 段=%d' % (len(ac), sum(len(v) for v in ac.values())))
print('B 帧=%d  C 帧=%d' % (
    sum(s['f1'] - s['f0'] + 1 for v in ab.values() for s in v),
    sum(s['f1'] - s['f0'] + 1 for v in ac.values() for s in v)))

names = b.get('names') or []
print('\n--- 每号段数差异 ---')
allk = sorted(set(ab) | set(ac), key=int)
diff_ids = []
for k in allk:
    nb, nc_ = len(ab.get(k, [])), len(ac.get(k, []))
    if nb != nc_:
        diff_ids.append(k)
        print('号 %-3s  B %d 段 / C %d 段  (差 %+d)' % (k, nb, nc_, nb - nc_))
print('段数有变化的号:', diff_ids)


def expand(segs):
    """把段摊成 帧->who"""
    d = {}
    for s in segs:
        for f in range(int(s['f0']), int(s['f1']) + 1):
            d[f] = int(s['who'])
    return d


print('\n--- 逐帧归属差异（只看这些号）---')
tot = 0
for k in diff_ids:
    eb, ec = expand(ab.get(k, [])), expand(ac.get(k, []))
    fs = sorted(set(eb) | set(ec))
    runs = []
    for f in fs:
        wb, wc_ = eb.get(f), ec.get(f)
        if wb == wc_:
            continue
        if runs and runs[-1][2] == wb and runs[-1][3] == wc_ and f == runs[-1][1] + 1:
            runs[-1][1] = f
        else:
            runs.append([f, f, wb, wc_])
    if not runs:
        continue
    print('号 %s:' % k)
    for f0, f1, wb, wc_ in runs:
        tot += f1 - f0 + 1
        nm = lambda w: (names[w] if isinstance(w, int) and 0 <= w < len(names) else ('未归人' if w == -1 else str(w)))
        print('   帧 %d~%d (%d 帧)  C=%s → B=%s   [%s~%s]' % (
            f0, f1, f1 - f0 + 1, nm(wc_), nm(wb),
            '%d:%02d.%02d' % (f0 // 1800, (f0 // 30) % 60, f0 % 30),
            '%d:%02d.%02d' % (f1 // 1800, (f1 // 30) % 60, f1 % 30)))
print('归属不同的帧合计: %d' % tot)

print('\n--- B 的号 12 / 38 / 40 段明细 ---')
for k in ('12', '38', '40'):
    for tag, a in (('C', ac), ('B', ab)):
        segs = a.get(k) or []
        print('  %s 号 %s: %d 段' % (tag, k, len(segs)))
        for s in segs:
            nm = names[s['who']] if 0 <= s['who'] < len(names) else ('未归人' if s['who'] == -1 else str(s['who']))
            print('     %d~%d (%d 帧) %s' % (s['f0'], s['f1'], s['f1'] - s['f0'] + 1, nm))

print('\n--- 每人帧数 ---')
for w in range(len(names)):
    fb = sum(s['f1'] - s['f0'] + 1 for v in ab.values() for s in v if s['who'] == w)
    fc = sum(s['f1'] - s['f0'] + 1 for v in ac.values() for s in v if s['who'] == w)
    print('  %-4s B %5d  C %5d  (差 %+d)' % (names[w], fb, fc, fb - fc))
fb = sum(s['f1'] - s['f0'] + 1 for v in ab.values() for s in v if s['who'] == -1)
fc = sum(s['f1'] - s['f0'] + 1 for v in ac.values() for s in v if s['who'] == -1)
print('  未归人 B %5d  C %5d  (差 %+d)' % (fb, fc, fb - fc))
