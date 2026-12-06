"""临时分析（只读 pose_exp_results.json）：
把 gapLimitFor() 的「遮挡判据」从「地面距离 <1 m」换成「图像框重叠」，
上限保持 8/30 不动，看 170 s 上 ID 数变化、以及 t=2.333 那例 #4 能不能接回。

判据定义（用户口径）：
  一条断轨轨迹 tr 的上限 = 30 帧，当且仅当
      「tr 最后一次被观测到的框（像素）」被「当前帧某个检测框」吃掉 >= 阈值。
  吃掉的比例 = 交面积 / tr 最后那个框的面积（即"包含度"，不是 IoU）。
  用包含度的理由：远区小人框小、被近处大人框罩住时 IoU 天然很小
  （本例 0.096），但"我原来占的地方被占了"这件事用包含度才看得出来。

阈值扫描 0.10 / 0.15 / 0.20 / 0.30，另跑基线（地面距离）对照。
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402
import _t_gap_story as S    # noqa: E402


def inter_area(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if (w > 0 and h > 0) else 0.0


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def cont_ratio(small, big):
    """small 被 big 吃掉的比例。"""
    A = area(small)
    if A <= 0:
        return 0.0
    return inter_area(small, big) / A


def track(rows, Hg, occ_th=None, stat=None):
    """occ_th=None → 基线（地面距离判据）；否则用图像包含度判据。"""
    active, next_id, out = [], 1, []

    def gap_limit(tr, infos, i):
        if occ_th is None:                      # ---- 基线：地面距离 ----
            for o in active:
                if o is tr:
                    continue
                if math.hypot(tr['kf']['p'][0] - o['kf']['p'][0],
                              tr['kf']['p'][1] - o['kf']['p'][1]) < 1.0:
                    if stat is not None:
                        stat['n_occ'] = stat.get('n_occ', 0) + 1
                        if i - tr['last'] >= 2 and i - o['last'] >= 2:
                            stat['n_zombie'] = stat.get('n_zombie', 0) + 1
                    return S.MAX_GAP_OCC
            return S.MAX_GAP
        # ---- 新判据：我最后那个框被当前帧某个检测框吃掉 ----
        lb = tr['lastbox']
        if lb is None:
            return S.MAX_GAP
        hit = False
        for it in infos:
            if cont_ratio(lb, it['box']) >= occ_th:
                hit = True
                break
        if stat is not None:
            stat['n_eval'] = stat.get('n_eval', 0) + 1
            if hit:
                stat['n_occ'] = stat.get('n_occ', 0) + 1
                # "假遮挡"：被占着，但占位的那个框属于一条同样断了 >=2 帧的轨迹
                for o in active:
                    if o is tr or i - o['last'] < 2:
                        continue
                    for it in infos:
                        if cont_ratio(lb, it['box']) >= occ_th and \
                           cont_ratio(o['lastbox'], it['box']) >= occ_th:
                            stat['n_zombie'] = stat.get('n_zombie', 0) + 1
                            break
        return S.MAX_GAP_OCC if hit else S.MAX_GAP

    for i, row in enumerate(rows):
        t, boxes = row[0], (row[1] or [])
        infos = []
        for j, p in enumerate(boxes):
            m = S.measure(p, Hg)
            if not m:
                continue
            b = p['bbox']
            m['box'] = (b[0] * S.W, b[1] * S.H, b[2] * S.W, b[3] * S.H)
            m['j'] = j
            infos.append(m)
        for tr in active:
            S.kf_predict(tr['kf'])

        active_now = [tr for tr in active if i - tr['last'] <= gap_limit(tr, infos, i)]
        used = [False] * len(infos)
        cur = []
        if active_now and infos:
            nT, nD = len(active_now), len(infos)
            N = max(nT, nD)
            BIG, UNMATCH = 1e6, 1e5
            C = [[0.0] * N for _ in range(N)]
            pinfo = [[None] * N for _ in range(N)]
            for r in range(N):
                for c in range(N):
                    if r < nT and c < nD:
                        tr, it = active_now[r], infos[c]
                        gap = i - tr['last']
                        gl = min(gap, S.MAX_GAP)
                        step = math.hypot(it['f'][0] - tr['z'][0],
                                          it['f'][1] - tr['z'][1])
                        size_ok = (0.5 <= (it['w'] + 1) / (tr['w'] + 1) <= 2.0 and
                                   0.5 <= (it['h'] + 1) / (tr['h'] + 1) <= 2.0)
                        if step > S.MAX_STEP * gl + 0.05 or not size_ok:
                            C[r][c] = BIG
                        else:
                            y, Ss, d2 = S.kf_innovate(tr['kf'], it['f'])
                            C[r][c] = math.sqrt(d2) + 0.2 * step
                            pinfo[r][c] = dict(step=step, y=y, S=Ss)
                    else:
                        C[r][c] = UNMATCH if (r < nT or c < nD) else 0.0
            asg = S.hungarian(C)
            for r in range(nT):
                c = asg[r]
                pc = pinfo[r][c] if 0 <= c < nD else None
                if not pc:
                    continue
                tr, it = active_now[r], infos[c]
                used[c] = True
                S.kf_update(tr['kf'], pc['y'], pc['S'])
                tr['z'] = it['f']
                tr['w'], tr['h'], tr['last'] = it['w'], it['h'], i
                tr['lastbox'] = it['box']
                cur.append((tr['id'], it))
        for j, it in enumerate(infos):
            if used[j]:
                continue
            tr = {'id': next_id, 'kf': S.kf_new(it['f'][0], it['f'][1]), 'z': it['f'],
                  'w': it['w'], 'h': it['h'], 'last': i, 'lastbox': it['box']}
            next_id += 1
            active.append(tr)
            cur.append((tr['id'], it))
        for k in range(len(active) - 1, -1, -1):
            if i - active[k]['last'] > gap_limit(active[k], infos, i):
                active.pop(k)
        out.append((t, cur))
    return out, next_id - 1


def summarize(tag, out, nid, stat):
    life = {}
    for _, cur in out:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
    lens = sorted(life.values())
    short = sum(1 for v in lens if v <= 5)
    # #4 那一例：1.667 s 在 (1.1,8.9) 附近 → 2.333 s 在 (1.15,8.9) 附近
    def near(t, xy, tol=0.6):
        best = None
        for tt, cur in out:
            if abs(tt - t) > 1e-6:
                continue
            for tid, it in cur:
                d = math.hypot(it['f'][0] - xy[0], it['f'][1] - xy[1])
                if d < tol and (best is None or d < best[0]):
                    best = (d, tid)
        return best
    g = near(1.667, (1.11, 8.98))
    b = near(2.333, (1.15, 8.89))
    same = '接回' if (g and b and g[1] == b[1]) else '换号'
    print('%-14s ID %3d  ≤5帧 %3d  平均 %4.0f 帧  %s  (%s→%s)  遮挡触发 %5s 僵尸 %5s'
          % (tag, nid, short, (sum(lens) / len(lens)) if lens else 0, same,
             ('#%d' % g[1]) if g else '-', ('#%d' % b[1]) if b else '-',
             stat.get('n_occ', 0), stat.get('n_zombie', '-')))
    return same


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    print('数据集：%d 帧，t=%.2f~%.2f' % (len(rows), rows[0][0], rows[-1][0]))

    for tag, th in (('基线 地面<1m', None), ('包含度 ≥0.10', 0.10),
                    ('包含度 ≥0.15', 0.15), ('包含度 ≥0.20', 0.20),
                    ('包含度 ≥0.30', 0.30)):
        st = {}
        out, nid = track(rows, Hg, th, st)
        summarize(tag, out, nid, st)


if __name__ == '__main__':
    main()
