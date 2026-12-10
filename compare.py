# -*- coding: utf-8 -*-
"""对齐两份回合结果，输出对照表。

用法：python compare.py --mine 我方.csv --theirs 对方.csv --out 对照.csv
路径全部由参数传入，不再写死。
"""
import argparse
import csv


def load_mine(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            rows.append((int(r['idx']), float(r['t_start_abs']), float(r['t_end_abs'])))
    return rows


def load_theirs(path):
    rows = []
    with open(path, encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rows.append((int(r['回合']), float(r['开始秒']), float(r['结束秒']),
                         r['判断依据'], float(r['精彩评分']), int(r['疑似击球数'])))
    return rows


def overlap(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[1], b[1]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mine', required=True)
    ap.add_argument('--theirs', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    mine = load_mine(a.mine)
    theirs = load_theirs(a.theirs)
    used = set()
    rows = []
    for m in mine:
        best, best_ov = None, 0.0
        for t in theirs:
            ov = overlap(m, t)
            if ov > best_ov:
                best, best_ov = t, ov
        if best and best_ov >= 0.3:
            used.add(best[0])
            rows.append([m[0], '%.2f' % m[1], '%.2f' % m[2], '%.2f' % (m[2] - m[1]),
                         best[0], '%.2f' % best[1], '%.2f' % best[2],
                         '%.2f' % (best[2] - best[1]), '%.2f' % best_ov, best[3],
                         best[4], best[5]])
        else:
            rows.append([m[0], '%.2f' % m[1], '%.2f' % m[2], '%.2f' % (m[2] - m[1]),
                         '', '', '', '', '', '', '', ''])
    for t in theirs:
        if t[0] in used:
            continue
        rows.append(['', '', '', '', t[0], '%.2f' % t[1], '%.2f' % t[2],
                     '%.2f' % (t[2] - t[1]), '', t[3], t[4], t[5]])
    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['我方#', '我方起', '我方止', '我方时长', '朋友#', '朋友起', '朋友止',
                    '朋友时长', '重叠秒', '朋友判据', '朋友评分', '疑似击球数'])
        w.writerows(rows)
    print('mine=%d theirs=%d matched=%d' % (len(mine), len(theirs), len(used)))
    for r in rows:
        print('  %-3s %-7s %-7s %-6s | %-3s %-7s %-7s %-6s | ov=%-5s %s' % (
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]))


if __name__ == '__main__':
    main()
