"""临时分析：8/30 两档上限的设计缺陷验证 + ID 寿命分布。

用户说：170 s 里只有 20 s 处一次上下场，每场场上始终 4 人。
那么 122 个 ID 全部是「同一个人被切碎」，不是新人。
顺便验证「僵尸互保」：两条都已断 >=2 帧的轨迹，是否在互相触发 30 帧档。
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs           # noqa: E402
import _t_gap_story as S            # noqa: E402

W, H = 640, 360


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), W, H)
    rows = d['people']['ylp640']
    S.MAX_GAP_OCC = 30
    stat = {}
    out, nid = S.track_rows(rows, Hg, -1, -1, verbose=False,
                            gap_plain=8, stat=stat)

    life = {}
    first, last = {}, {}
    for t, cur in out:
        for i, it in cur:
            life[i] = life.get(i, 0) + 1
            first.setdefault(i, t)
            last[i] = t

    print('ID 总数 %d' % nid)
    print('遮挡档触发 %d 次（轨迹·帧）' % stat.get('n_occ_tr_frame', 0))
    print('  其中「对方还有检测」（真遮挡）%d 次' % stat.get('n_real_occ', 0))
    print('  其中「双方都断 >=2 帧」（僵尸互保）%d 次  ← %.1f%%'
          % (stat.get('n_zombie', 0),
             100.0 * stat.get('n_zombie', 0) / max(1, stat.get('n_occ_tr_frame', 0))))

    lens = np.array(sorted(life.values(), reverse=True))
    print('\nID 寿命（帧）：最长 %d, 第2 %d, 第3 %d, 第4 %d, 第5 %d'
          % tuple(list(lens[:5]) + [0] * (5 - min(5, len(lens)))))
    for thr in (1000, 500, 200, 100, 30, 5):
        print('  寿命 > %4d 帧（%5.1f s）的 ID：%3d 个' % (thr, thr / 30.0, int((lens > thr).sum())))
    print('\n寿命前 8 名的 ID：出生 t / 死亡 t / 帧数')
    for i in sorted(life, key=lambda z: -life[z])[:8]:
        print('  #%-3d  %7.2f s → %7.2f s  %4d 帧' % (i, first[i], last[i], life[i]))


if __name__ == '__main__':
    main()
