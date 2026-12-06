"""临时分析：用 index.html 的精确追踪（匈牙利 + 卡尔曼）跑 0~170 s，
统计断轨把「4 个真人」切成了多少个 ID、每段多长，以及不同上限配置的对比。

只读 pose_exp_results.json，不写生产文件。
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
    for var in ('ylp640', 'ylp320', 'ylp256'):
        if var not in d['people']:
            continue
        rows = d['people'][var]
        print('\n===== %s  (%d 帧, %.1f s) =====' % (var, len(rows), rows[-1][0]))
        for gp, go in ((8, 30), (20, 30), (20, 90), (25, 90), (8, 90), (90, 90)):
            S.MAX_GAP_OCC = go
            stat = {}
            out, nid = S.track_rows(rows, Hg, -1, -1, verbose=False,
                                    gap_plain=gp, stat=stat)
            life = {}
            for t, cur in out:
                for i, it in cur:
                    life[i] = life.get(i, 0) + 1
            lens = sorted(life.values())
            short = sum(1 for v in lens if v <= 5)
            pairs = stat.get('pairs', {})
            top = sorted(pairs.items(), key=lambda z: -z[1])[:3]
            print('  上限 %2d/%2d → ID %3d 个，≤5 帧的短命 ID %d 个，'
                  '每 ID 平均 %.0f 帧，最长 %d 帧'
                  % (gp, go, nid, short, np.mean(lens), max(lens)))
            print('      遮挡档触发 %d 次（轨迹·帧），涉及 %d 对轨道；最多的是 %s'
                  % (stat.get('n_occ_tr_frame', 0), len(pairs),
                     ', '.join('#%d/#%d×%d' % (a, b, c) for (a, b), c in top) or '无'))


if __name__ == '__main__':
    main()
