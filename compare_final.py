# -*- coding: utf-8 -*-
"""最终对比：本算法 v4 vs 朋友 TwoPass（对齐人工标注，长回合优先）"""
import csv
import json

MANUAL = r'P:\tracknet\sig\manual.csv'
FRIEND = r'P:\tracknet\outFriend\rallies.csv'
MINE = r'P:\tracknet\sig\segments.json'


def ov(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def load_friend():
    return [(float(r['开始秒']), float(r['结束秒'])) for r in
            csv.DictReader(open(FRIEND, encoding='utf-8-sig'))]


def load_mine():
    segs = json.load(open(MINE, encoding='utf-8'))
    return [(g['start'], g['end'], g['hits'], g['motion'], g['conf']) for g in segs]


def evaluate(name, manual, segs):
    long_stats = []
    hits = 0
    for s, e in manual:
        dur = e - s
        cov = sum(ov(s, e, a, b) for a, b, *_ in segs) / dur
        best = max((ov(s, e, a, b) for a, b, *_ in segs), default=0)
        ok = best >= max(0.6, 0.35 * dur) or cov >= 0.6
        bi = -1
        if ok:
            bi = max(range(len(segs)), key=lambda i: ov(s, e, segs[i][0], segs[i][1]))
        if dur >= 8:
            long_stats.append((s, e, ok, (segs[bi][0] - s) if ok else None,
                               (segs[bi][1] - e) if ok else None, segs[bi] if ok else None))
        if ok:
            hits += 1
    used = set()
    for s, e in manual:
        dur = e - s
        ovs = [ov(s, e, a, b) for a, b, *_ in segs]
        if max(ovs, default=0) >= max(0.6, 0.35 * dur) or sum(ovs) / dur >= 0.6:
            used.add(int(max(range(len(segs)), key=lambda i: ovs[i])))
    fp = [i for i in range(len(segs)) if i not in used]

    print('\n== %s ==' % name)
    print(' 长回合(>=8s):')
    okn = 0
    for s, e, ok, ds, de, g in long_stats:
        okn += ok
        if ok:
            print('   %6.2f-%6.2f (%5.1fs) %s  ds=%+5.2f de=%+5.2f' %
                  (s, e, e - s, 'OK ', ds, de))
        else:
            print('   %6.2f-%6.2f (%5.1fs) MISS' % (s, e, e - s))
    ds_all = [abs(x[3]) for x in long_stats if x[2]]
    de_all = [abs(x[4]) for x in long_stats if x[2]]
    print(' 长回合检测率 %d/%d，起点|误差|均 %.2fs，终点|误差|均 %.2fs' %
          (okn, len(long_stats), sum(ds_all) / max(1, len(ds_all)),
           sum(de_all) / max(1, len(de_all))))
    print(' 全部回合检测率 %d/%d；检测段 %d，未匹配 %d（共 %.0fs）' %
          (hits, len(manual), len(segs), len(fp),
           sum(segs[i][1] - segs[i][0] for i in fp)))

    # 精度（按时长加权）：被人工回合覆盖的检测时长占比
    covered = 0.0
    for a, b, *_ in segs:
        covered += sum(ov(a, b, s, e) for s, e in manual)
    pred = sum(b - a for a, b, *_ in segs)
    print(' 检测总时长 %.0fs，其中落在人工回合内 %.0f%%' % (pred, 100 * covered / max(1, pred)))
    return okn, len(long_stats)


if __name__ == '__main__':
    manual = [(float(r['start_s']), float(r['end_s'])) for r in
              csv.DictReader(open(MANUAL, encoding='utf-8-sig'))]
    evaluate('本算法 v4', manual, load_mine())
    evaluate('朋友 TwoPass', manual, [(a, b) for a, b in load_friend()])
