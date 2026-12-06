"""用户报的两个现象，一次查清：
1. t=8.27 s「#3 突然变 #5」——人没动、框底部下移、脚点跳。
2. 「断后未重连」有多少：轨迹结束后，同一位置附近很快又冒出新的 ID。

未重连的判据：轨迹 A 最后一次观测 (t_end, 脚点, 框)，若在 [t_end, t_end+W] 内
有另一条轨迹 B 的**首次观测**落在 A 终点 1 m 以内，就算「该接没接」。
羽毛球两拍之间人基本不动，1 m 内 1~3 秒后出现的几乎必然是同一人。
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402
import _t_gap_story as S    # noqa: E402
import _t_fix_occ as F      # noqa: E402


def run_all(rows, Hg, occ):
    out, nid = F.track(rows, Hg, occ, {})
    seq = {}
    for t, cur in out:
        for tid, it in cur:
            seq.setdefault(tid, []).append((t, it['f'], it['score'], it['box'], it['h']))
    return out, nid, seq


def show_window(out, t0, t1):
    print('  t       ID   脚点(米)        框(640×360)              高  分数')
    for t, cur in out:
        if not (t0 <= t <= t1):
            continue
        for tid, it in cur:
            b = it['box']
            print('  %5.2f  #%-3d (%.2f,%.2f)  x[%5.1f,%5.1f] y[%5.1f,%5.1f]  %4.0f  %.2f'
                  % (t, tid, it['f'][0], it['f'][1],
                     b[0], b[2], b[1], b[3],
                     it['h'], it['score']))


def unreconnected(seq, W, tol=1.0):
    """轨迹 A 结束后 W 帧内，1 m 内出现新轨迹 B 的首帧 → 该接未接。"""
    starts = {}
    ends = {}
    for tid, s in seq.items():
        starts[tid] = s[0]
        ends[tid] = s[-1]
    hits = []
    for tid, (te, fe, se, be, he) in ends.items():
        best = None
        for oid, (ts, fs, ss, bs, hs) in starts.items():
            if oid == tid or ts <= te:
                continue
            if (ts - te) * 30.0 > W:
                continue
            d = math.hypot(fs[0] - fe[0], fs[1] - fe[1])
            if d > tol:
                continue
            size_ok = 0.5 <= (hs + 1) / (he + 1) <= 2.0
            if not size_ok:
                continue
            if best is None or ts < best[0]:
                best = (ts, oid, d)
        if best:
            hits.append((tid, te, best[1], best[0], best[2], round((best[0] - te) * 30)))
    return hits


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']

    for tag, occ in (('新判据 包含度0.20', 0.20),):
        out, nid, seq = run_all(rows, Hg, occ)
        print('==== %s：ID %d ====' % (tag, nid))
        # 1) 8.27 s 那例
        print('\n【1】t=7.7~8.6 s 逐帧（找 #3 → #5 的那一下）')
        show_window(out, 7.7, 8.6)

        # #3 与 #5 的完整生平
        print('\n【2】#3 / #5 的起止')
        for tid in (3, 5):
            s = seq.get(tid)
            if not s:
                print('  #%d 不存在' % tid); continue
            print('  #%-3d t=%.2f~%.2f  %d 帧  起(%.2f,%.2f) 终(%.2f,%.2f)'
                  % (tid, s[0][0], s[-1][0], len(s),
                     s[0][1][0], s[0][1][1], s[-1][1][0], s[-1][1][1]))

        # 2) 未重连统计
        print('\n【3】断后未重连（A 结束后 W 帧内、1 m 内出现新 ID）')
        for W in (8, 20, 30, 90):
            hits = unreconnected(seq, W)
            print('  窗口 %2d 帧：%3d 例' % (W, len(hits)))
        hits = unreconnected(seq, 30)
        print('  窗口 30 帧的全部 %d 例（按断帧数分组）：' % len(hits))
        for lo, hi in ((1, 2), (3, 8), (9, 30)):
            grp = [h for h in hits if lo <= h[5] <= hi]
            print('   断 %d~%d 帧：%d 例' % (lo, hi, len(grp)))
            for tid, te, oid, ts, d, g in sorted(grp, key=lambda x: x[1]):
                print('      #%-3d 止于 %6.2f → 新 #%-3d 起于 %6.2f（断 %2d 帧，距 %.2f m）'
                      % (tid, te, oid, ts, g, d))


if __name__ == '__main__':
    main()
