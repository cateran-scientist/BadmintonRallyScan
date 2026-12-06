"""新遮挡判据的副作用量化（只读 pose 数据）。

判据换成「我最后那个框被当前帧某检测框吃掉 >=20%」之后，ID 从 122 降到 90、
#4 接回。但新判据把"上限提到 30"的轨迹·帧从 4600 打到 45000（10 倍），
必须确认不是靠"随便接回"换来的。

两道检查：
1. 接回质量：每次 gap>=4 帧后重新配上时，脚点位移 / 断帧数 = 等效能见速度。
   羽毛球横向移动上限约 6 m/s，>10 m/s 基本就是接到了别人身上。
2. 轨迹长度分布：170 s 里只有 5 个真人，理想 ID 应有 5~8 条贯穿全程的长轨迹。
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


def audit(tag, out, nid):
    obs = {}
    for t, cur in out:
        for tid, it in cur:
            obs.setdefault(tid, []).append((t, it['f'], it['score']))
    gaps, jumps = [], []
    for tid, seq in obs.items():
        for (t1, f1, s1), (t2, f2, s2) in zip(seq, seq[1:]):
            d = math.hypot(f2[0] - f1[0], f2[1] - f1[1])
            dn = (t2 - t1) * 30.0                       # 断了几帧
            if dn <= 1.5:
                continue
            if d > 6.0 * dn / 30.0:                     # 超过 6 m/s
                jumps.append((d / (dn / 30.0), tid, t1, t2, d, int(dn)))
            gaps.append((d, int(dn), tid, t1))
    lens = sorted((len(v) for v in obs.values()), reverse=True)
    print('%-12s 断后重连 %5d 次 | 超 6m/s 的 %3d 次 (%.1f%%) | 最长 6 条轨迹帧数 %s'
          % (tag, len(gaps), len(jumps), 100.0 * len(jumps) / max(1, len(gaps)),
             lens[:6]))
    if jumps:
        jumps.sort(reverse=True)
        for v, tid, t1, t2, d, dn in jumps[:6]:
            print('      #%-3d t=%.2f→%.2f 断 %2d 帧 位移 %.2f m = %.1f m/s'
                  % (tid, t1, t2, dn, d, v))
    return gaps, jumps


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    for tag, th in (('基线 地面<1m', None), ('包含度 ≥0.20', 0.20)):
        out, nid = F.track(rows, Hg, th, {})
        audit(tag, out, nid)
        print()


if __name__ == '__main__':
    main()
