"""断后未重连：按「ID」而非「例」全面记账。

问题：170 s 里 90 个 ID，其中断了以后没被接回（人被换号）的有多少个？

记账口径（全部用当前生产参数：MAX_STEP=0.40 / MAX_GAP=8 / 包含度 0.20）：
  对每条轨迹 A 取其最后一次观测 (t_end, 脚点, 框高)：
    · 若 A 的最后观测就是片子最后一帧          → 存活（没断）
    · 否则在 (t_end, t_end+W] 内找 B 的首帧：
        - 落在 A 终点 tol 米内 且 尺寸比 0.5~2   → 未重连（人接着走，但换了号）
        - 不存在这样的 B                        → 无后继（人离场 / 误检消失）
  A 的寿命 ≥ MINLIFE 帧才算「一条真轨迹」，否则归入「短命误检」，单列。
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


def build(occ=0.20):
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    out, nid = F.track(rows, Hg, occ, {})
    seq = {}
    for t, cur in out:
        for tid, it in cur:
            seq.setdefault(tid, []).append((t, it['f'], it['box'], it['h']))
    return out, nid, seq


def classify(seq, W, tol=1.0, minlife=15, last_t=None):
    """返回 (存活, 未重连, 无后继, 短命, 明细)。"""
    alive, split, dead, short, detail = [], [], [], [], []
    for tid, s in seq.items():
        t_end = s[-1][0]
        life = len(s)
        if last_t is not None and t_end >= last_t - 1e-6:
            alive.append((tid, life, t_end))
            continue
        if life < minlife:
            short.append((tid, life, t_end))
            continue
        fe = s[-1][1]
        he = s[-1][3]
        cand = []
        for oid, o in seq.items():
            if oid == tid:
                continue
            ts, fs, bs, hs = o[0]
            if ts <= t_end:
                continue
            gap = (ts - t_end) * 30.0
            if gap > W:
                continue
            dd = math.hypot(fs[0] - fe[0], fs[1] - fe[1])
            size_ok = 0.5 <= (hs + 1) / (he + 1) <= 2.0
            cand.append((gap, dd, oid, size_ok, len(o)))
        near = [c for c in cand if c[1] <= tol and c[3]]
        if near:
            near.sort()
            split.append((tid, life, t_end, near[0][2], near[0][0], near[0][1]))
            detail.append(('split', tid, life, t_end, near[0]))
        else:
            far = sorted(cand)[:1]
            dead.append((tid, life, t_end, far[0] if far else None))
    return alive, split, dead, short, detail


def main():
    out, nid, seq = build(0.20)
    last_t = out[-1][0]
    print('完整性检查：ID %d 个、帧 %d 个（t=%.2f~%.2f）、轨迹条目 %d'
          % (nid, len(out), out[0][0], last_t, sum(len(s) for s in seq.values())))
    print()
    for W in (8, 30, 90):
        alive, split, dead, short, _ = classify(seq, W, last_t=last_t)
        print('窗口 %2d 帧（%.1f s）：' % (W, W / 30.0))
        print('   存活未断（最后观测在片尾）  %3d 条' % len(alive))
        print('   ★未重连（断了、人接着走却换了号）%3d 条' % len(split))
        print('   无后继（人离场 / 误检消失）  %3d 条' % len(dead))
        print('   短命 <15 帧（误检，不计入）   %3d 条' % len(short))
        print('   合计 %d' % (len(alive) + len(split) + len(dead) + len(short)))
        print()

    # 明细：30 帧窗口
    alive, split, dead, short, _ = classify(seq, 30, last_t=last_t)
    print('=== 未重连明细（窗口 30 帧，%d 条）===' % len(split))
    print('   原ID  寿命  止于    新ID  断(帧)  距(m)')
    for tid, life, t_end, oid, gap, dd in sorted(split, key=lambda x: x[2]):
        print('   #%-4d %4d  %5.2fs  #%-4d %4d   %.2f'
              % (tid, life, t_end, oid, round(gap), dd))

    print('\n=== 存活 / 无后继 / 短命 一览 ===')
    print(' 存活：%s' % ', '.join('#%d(%d帧,止%.1fs)' % (a[0], a[1], a[2]) for a in alive))
    print(' 无后继（寿命≥15帧）：')
    for tid, life, t_end, far in sorted(dead, key=lambda x: x[2]):
        tag = ('最近的新 ID 在 %d 帧后、%.1f m 外' % (round(far[0]), far[1])) if far else '窗口内没有新 ID（不含更晚出现的）'
        print('   #%-4d %4d帧  止于 %5.2fs  %s' % (tid, life, t_end, tag))
    print(' 短命 %d 条：%s' % (len(short), ', '.join('#%d(%d帧)' % (a[0], a[1]) for a in
                                                sorted(short, key=lambda x: x[1]))))


if __name__ == '__main__':
    main()
