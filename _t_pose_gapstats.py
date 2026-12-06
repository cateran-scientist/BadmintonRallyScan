"""临时分析（不改生产代码）：170s 人形数据里的「断轨」统计 + 新脚点方案可行性。

数据源：pose_exp_results.json（0~170 s、30 fps、3 个变体）。
口径：复刻 index.html 的 trackRows()——米制脚点 + 位移门限 0.40 m/帧、
非遮挡断轨上限 8 帧、疑似遮挡（两人预测位置相距 <1 m）上限 30 帧。

输出四块：
1) 每个变体：帧数、平均人数、ID 总数；
2) 断轨间隔分布（1~8 / 9~30 / 31~60 / 61~90 / >90 帧），以及放宽上限能救回多少条；
3) 「人数掉下去又很快回来」的疑似遮挡事件数 + 持续帧数；
4) 新脚点方案（踝→脚底外延 + 躯干垂线与两脚底连线求交）的可用性与改动幅度。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import rally_stream as rs   # noqa: E402

W, H = 640, 360
FPS = 30
MAX_STEP = 0.40
MAX_GAP = 8
MAX_GAP_OCC = 30
# rs._ground_homography 输出的是 120x264 的俯视画布像素，换算成米（6.1 x 13.4 m）
SC = (rs.COURT_W_M / rs.GR_W, rs.COURT_L_M / rs.GR_H)


def load_court():
    with open(ROOT / 'app_state.json', encoding='utf-8') as f:
        st = json.load(f)
    for k, v in st.items():
        if isinstance(v, dict) and 'annot.mp4' in str(k):
            return v.get('court')
    return None


def inv3(H):
    return np.linalg.inv(np.asarray(H, np.float64))


def proj(Himg2ground, x, y):
    v = Himg2ground @ np.array([x, y, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (v[0] / v[2] * SC[0], v[1] / v[2] * SC[1])


def torso_x(bbox, kp):
    xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
    if len(xs) >= 2:
        return sum(xs) / len(xs)
    return (bbox[0] + bbox[2]) / 2.0


def measure(p, Hi):
    b = p['bbox']
    kp = p['kpts']
    ix = torso_x(b, kp) * W
    iy = b[3] * H
    f = proj(Hi, ix, iy)
    if f is None or not all(map(math.isfinite, f)):
        return None
    if f[0] < -12 or f[0] > 18 or f[1] < -12 or f[1] > 26:
        return None
    return dict(f=f, w=(b[2] - b[0]) * W, h=(b[3] - b[1]) * H, ix=ix, iy=iy)


def run_tracker(rows, Hi, gap_plain=MAX_GAP, gap_occ=MAX_GAP_OCC, collect=False):
    """复刻前端 trackRows 的主要判据（贪心匹配代替匈牙利，这里只统计用）。"""
    active = []
    next_id = 1
    births = []
    reconnect = []      # [k 帧, 米制位移, 遮挡比例]
    pos_by_frame = []   # 每帧所有检测的米制位置，用于判「断轨期间旁边一直有人」
    life = {}           # id -> 命中帧数
    for i, row in enumerate(rows):
        t, boxes = row[0], (row[1] or [])
        infos = []
        for p in boxes:
            m = measure(p, Hi)
            if m:
                infos.append(m)
        pos_by_frame.append([m['f'] for m in infos])
        for tr in active:
            tr['pred'] = tr['z']
        live = [tr for tr in active if i - tr['last'] <= gap_occ]
        used = [False] * len(infos)
        cand = []
        for tr in live:
            gl = gap_occ
            for o in live:
                if o is tr:
                    continue
                if math.hypot(tr['pred'][0] - o['pred'][0],
                              tr['pred'][1] - o['pred'][1]) < 1.0:
                    gl = gap_occ
                    tr['occ'] = True
                    break
            else:
                tr['occ'] = False
                gl = gap_plain
            if i - tr['last'] > gl:
                continue
            for j, it in enumerate(infos):
                gap = i - tr['last']
                step = math.hypot(it['f'][0] - tr['z'][0], it['f'][1] - tr['z'][1])
                size_ok = (0.5 <= (it['w'] + 1) / (tr['w'] + 1) <= 2.0 and
                           0.5 <= (it['h'] + 1) / (tr['h'] + 1) <= 2.0)
                if step > MAX_STEP * min(gap, MAX_GAP) + 0.05 or not size_ok:
                    continue
                cand.append((step + 0.2 * step, tr, j, gap, step))
        cand.sort(key=lambda z: z[0])
        for _, tr, j, gap, step in cand:
            if used[j] or tr.get('taken'):
                continue
            used[j] = True
            tr['taken'] = True
            it = infos[j]
            if gap > 1 and collect:
                near = 0
                for q in range(tr['last'] + 1, i):
                    for f2 in (pos_by_frame[q] if q < len(pos_by_frame) else []):
                        if math.hypot(f2[0] - tr['z'][0], f2[1] - tr['z'][1]) < 1.5:
                            near += 1
                            break
                occ = near / max(1, gap - 1)
                reconnect.append([gap, step, occ])
            tr['z'] = it['f']
            tr['w'], tr['h'] = it['w'], it['h']
            tr['last'] = i
            life[tr['id']] = life.get(tr['id'], 0) + 1
        for tr in live:
            tr.pop('taken', None)
        for j, it in enumerate(infos):
            if used[j]:
                continue
            tr = dict(id=next_id, z=it['f'], pred=it['f'], w=it['w'], h=it['h'], last=i)
            next_id += 1
            active.append(tr)
            births.append(i)
            life[tr['id']] = 1
        active = [tr for tr in active if i - tr['last'] <= gap_occ]
    return dict(births=births, ids=next_id - 1, reconnect=reconnect, life=life)


def ankle_stats(rows):
    """新脚点方案的可用性：两踝置信度、垂线与两脚底连线的交点是否成立。"""
    n_both = n_one = n_none = 0
    cross_ok = cross_out = 0
    dy = []
    for row in rows:
        for p in (row[1] or []):
            b, kp = p['bbox'], p['kpts']
            if len(kp) < 17:
                n_none += 1
                continue
            ca, cb = kp[15][2], kp[16][2]
            ok = [i for i, c in ((15, ca), (16, cb)) if c >= 0.2]
            if len(ok) == 2:
                n_both += 1
            elif len(ok) == 1:
                n_one += 1
                continue
            else:
                n_none += 1
                continue
            soles = [kp[i][:2] for i in ok]
            if len(soles) == 2:
                spans = (min(soles[0][0], soles[1][0]), max(soles[0][0], soles[1][0]))
                tx = torso_x(b, kp)
                if spans[0] - 0.01 <= tx <= spans[1] + 0.01:
                    cross_ok += 1
                    # 垂线 x=tx 与两脚底连线的交点 y
                    x1, y1 = soles[0]
                    x2, y2 = soles[1]
                    if abs(x2 - x1) > 1e-6:
                        yv = y1 + (y2 - y1) * (tx - x1) / (x2 - x1)
                        dy.append((yv - b[3]) * H)
                else:
                    cross_out += 1
    return dict(both=n_both, one=n_one, none=n_none, cross_ok=cross_ok,
                cross_out=cross_out, dy=dy)


K_SOLE = 0.30   # 踝 → 脚底：沿小腿方向外延的系数（鞋底约在踝下 0.25~0.35 倍小腿长）


def sole_pts(kp):
    """以踝(15/16)为参考、沿「踝-膝」方向外延，估算两脚底；返回 [(x,y)] 与来源。"""
    out = []
    for an, kn in ((15, 13), (16, 14)):
        a, kn_ = kp[an], kp[kn]
        if a[2] < 0.2:
            continue
        if kn_[2] >= 0.2:
            vx, vy = a[0] - kn_[0], a[1] - kn_[1]
            n = math.hypot(vx, vy)
            if n > 1e-6:
                out.append((a[0] + K_SOLE * vx, a[1] + K_SOLE * vy))
                continue
        out.append((a[0], a[1]))
    return out


def foot_compare(rows, Himg2ground):
    """旧脚点（躯干 x + 框底）与提议脚点（躯干垂线 ∩ 两脚底连线）在地面上的差。"""
    ds = []
    n_new = n_old = 0
    for row in rows:
        for p in (row[1] or []):
            b, kp = p['bbox'], p['kpts']
            if len(kp) < 17:
                continue
            old = proj(Himg2ground, torso_x(b, kp) * W, b[3] * H)
            soles = sole_pts(kp)
            tx = torso_x(b, kp)
            if len(soles) == 2:
                (x1, y1), (x2, y2) = soles
                if abs(x2 - x1) > 1e-6:
                    wa = (tx - x1) / (x2 - x1)
                    if -0.15 <= wa <= 1.15:
                        yv = y1 + (y2 - y1) * wa
                        new = proj(Himg2ground, tx * W, yv * H)
                    else:
                        new = None
                else:
                    new = proj(Himg2ground, tx * W, (y1 + y2) / 2 * H)
            elif len(soles) == 1:
                new = proj(Himg2ground, soles[0][0] * W, soles[0][1] * H)
            else:
                new = None
            if old is None or new is None:
                continue
            n_new += 1
            ds.append(math.hypot(old[0] - new[0], old[1] - new[1]))
            n_old += 1
    return ds


def dip_stats(rows, max_rec=90):
    """人数掉下去又回来的事件：以掉下去前一帧的人数为基准，看多久恢复。"""
    counts = [len(r[1] or []) for r in rows]
    events = []
    i = 1
    while i < len(counts):
        base = counts[i - 1]
        if counts[i] < base:
            j = i
            while j < len(counts) and counts[j] < base:
                j += 1
            dur = (j - i) if j < len(counts) else None
            events.append((i, dur, base - min(counts[i:j] or [0])))
            i = j if j > i else i + 1
        else:
            i += 1
    dur = [d for _, d, _ in events if d is not None and d <= max_rec]
    return counts, events, dur


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    court = load_court()
    print('court:', bool(court))
    Hg = rs._ground_homography(court, W, H)   # 注意：它输出的是「图像 -> 俯视画布像素」
    Hi = Hg
    for v in d['variants']:
        rows = d['people'][v]
        nf = len(rows)
        counts = [len(r[1] or []) for r in rows]
        print('\n=== %s ===' % v)
        print('frames %d, people/frame avg %.2f, max %d, frames with 0 people %d'
              % (nf, np.mean(counts), max(counts), sum(1 for c in counts if c == 0)))

        base = run_tracker(rows, Hi, collect=False)
        wide = run_tracker(rows, Hi, gap_plain=90, gap_occ=90, collect=True)
        print('ID 总数：现状(8/30) %d → 放宽到 90 帧 %d（少换号 %d 次）'
              % (base['ids'], wide['ids'], base['ids'] - wide['ids']))

        bins = {'1-8': [], '9-30': [], '31-60': [], '61-90': [], '>90': []}
        for k, st, oc in wide['reconnect']:
            key = ('1-8' if k <= 8 else '9-30' if k <= 30 else '31-60' if k <= 60
                   else '61-90' if k <= 90 else '>90')
            bins[key].append((k, st, oc))
        for key, vals in bins.items():
            if vals:
                ks = [x[0] for x in vals]
                sts = [x[1] for x in vals]
                ocs = [x[2] for x in vals]
                print('  断轨 %s 帧：%d 次，中断中位 %.0f 帧，重连位移中位 %.2f m，'
                      '断轨期间旁边有人（遮挡）中位 %.0f%%'
                      % (key, len(vals), np.median(ks), np.median(sts),
                         100 * np.median(ocs)))
            else:
                print('  断轨 %s 帧：0 次' % key)
        long_gap = [1 for k, _s, _o in wide['reconnect'] if k > 30]
        print('  → 超过 30 帧上限、现在会换号的事件：%d 次' % len(long_gap))

        counts2, events, durs = dip_stats(rows)
        print('人数下降事件 %d 次；90 帧内恢复的 %d 次；恢复所需帧数中位 %.0f，最长 %d'
              % (len(events), len(durs), (np.median(durs) if durs else 0),
                 (max(durs) if durs else 0)))
        short = [x for x in durs if x <= 30]
        print('  其中 30 帧（1 s）内就恢复的：%d 次' % len(short))

        ds = foot_compare(rows, Hi)
        if ds:
            ds = np.array(ds)
            print('新旧脚点在地面上的距离：中位 %.2f m, p75 %.2f m, p95 %.2f m, 最大 %.2f m'
                  % (np.median(ds), np.percentile(ds, 75), np.percentile(ds, 95), ds.max()))

        a = ankle_stats(rows)
        dy = a['dy']
        print('踝部可用性：两踝都≥0.2 %d 人帧 / 只有一只 %d / 都没有 %d'
              % (a['both'], a['one'], a['none']))
        print('  两踝可用时，躯干垂线落在两脚之间 %d 次、落到脚外侧 %d 次（%.1f%%）'
              % (a['cross_ok'], a['cross_out'],
                 100.0 * a['cross_out'] / max(1, a['cross_ok'] + a['cross_out'])))
        if dy:
            dy = np.abs(np.array(dy))
            print('  新脚点 y 与框底 y 的差（px）：中位 %.1f, p25 %.1f, p75 %.1f, p95 %.1f'
                  % (np.median(dy), np.percentile(dy, 25),
                     np.percentile(dy, 75), np.percentile(dy, 95)))


if __name__ == '__main__':
    main()
