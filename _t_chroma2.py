"""色度实验 v2：把「骨架点色度」做成可比较的判据，找哪种取法最稳。

用户方案：每个骨架点取色（Lab a/b），组成向量；两人向量的「角度差」= 同一人可信度。

v1 的发现（_t_chroma.py）：
- 同一人（同轨迹隔 10~40 帧）角差中位 14.8°，异人（同帧两条长轨迹）44.2° → 有区分力
- 但 #4@1.667 vs #5@2.333（同一人）高达 56.0°：那一帧只有 0.23 分、人弯腰，
  髋点落在「上衣下摆/黑短裤」交界，肩点落在衣服边缘，取到的是混色。

v2 加三件事：
1. 分组：全部 17 点 / 躯干 4 点(5,6,11,12) / 上半身 8 点(肩肘髋)。
2. 置信度门槛：0.3 / 0.5。
3. 横向检验：t=2.333 那一帧，#5 与 #1/#2/#3 两两角差（能否用「最小角差」挑出正确的人）。
并把色度缓存到 npz，后面不用重复解码。
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cv2                  # noqa: E402
import rally_stream as rs   # noqa: E402
import _t_gap_story as S    # noqa: E402

PATCH = 2
CACHE = ROOT / 'sig' / 'chroma_kp.json'


def chroma_of_frame(lab, kpts, bbox, W, H, min_conf):
    x0, y0, x1, y1 = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
    out = {}
    for k in range(min(17, len(kpts))):
        x, y, c = kpts[k][0] * W, kpts[k][1] * H, kpts[k][2]
        if c < min_conf:
            continue
        if not (x0 - 2 <= x <= x1 + 2 and y0 - 2 <= y <= y1 + 2):
            continue
        xi, yi = int(round(x)), int(round(y))
        if xi < PATCH or yi < PATCH or xi >= W - PATCH or yi >= H - PATCH:
            continue
        pt = lab[yi - PATCH:yi + PATCH + 1, xi - PATCH:xi + PATCH + 1]
        out[k] = (float(np.median(pt[:, :, 1])) - 128.0,
                  float(np.median(pt[:, :, 2])) - 128.0, c,
                  (x - x0) / max(1.0, x1 - x0), (y - y0) / max(1.0, y1 - y0))
    return out


def angle_between(p, q, keys, min_norm=8.0, use_median=False):
    vals = []
    for k in keys:
        if k not in p or k not in q:
            continue
        a1, b1, c1 = p[k][0], p[k][1], p[k][2]
        a2, b2, c2 = q[k][0], q[k][1], q[k][2]
        n1, n2 = math.hypot(a1, b1), math.hypot(a2, b2)
        if n1 < min_norm or n2 < min_norm:      # 太接近灰/黑，方向无意义
            continue
        cosv = max(-1.0, min(1.0, (a1 * a2 + b1 * b2) / (n1 * n2)))
        vals.append((math.degrees(math.acos(cosv)), min(c1, c2), k))
    if not vals:
        return None, 0
    if use_median:
        return float(np.median([v[0] for v in vals])), len(vals)
    w = sum(v[1] for v in vals)
    return sum(v[0] * v[1] for v in vals) / max(1e-9, w), len(vals)


def build_cache():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), 640, 360)
    rows = d['people']['ylp640']
    S.MAX_GAP_OCC = 30
    tracks, _ = S.track_rows(rows, Hg, -1, -1, verbose=False, gap_plain=8)
    by_t = {round(t, 3): {tid: info for tid, info in cur} for t, cur in tracks}

    rng = np.random.default_rng(7)
    life = {}
    for t, cur in tracks:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
    long_ids = [i for i, v in life.items() if v > 1000]
    by_id = {}
    for t, cur in tracks:
        for tid, _ in cur:
            by_id.setdefault(tid, []).append(t)

    want = set()
    same_pairs, diff_pairs = [], []
    for tid in long_ids:
        fs = by_id[tid]
        for _ in range(150):
            i = int(rng.integers(0, max(1, len(fs) - 1)))
            j = i
            while j < len(fs) and (fs[j] - fs[i]) * 30.0 < 10:
                j += 1
            if j >= len(fs) or (fs[j] - fs[i]) * 30.0 > 40:
                continue
            same_pairs.append((tid, round(fs[i], 3), round(fs[j], 3)))
            want.add(round(fs[i], 3)); want.add(round(fs[j], 3))
    for t, cur in tracks:
        ids = [tid for tid, _ in cur if tid in long_ids]
        if len(ids) >= 2 and rng.random() < 0.03:
            for a in range(len(ids)):
                for b in range(a + 1, len(ids)):
                    diff_pairs.append((ids[a], ids[b], round(t, 3)))
                    want.add(round(t, 3))
    for ts in (1.667, 2.333, 2.300, 2.367):
        want.add(ts)

    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    store = {}
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1
        if t > 170.0:
            break
        tr = round(t, 3)
        if tr not in want:
            continue
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        for tid, info in by_t.get(tr, {}).items():
            c = chroma_of_frame(lab, info['p']['kpts'], info['p']['bbox'], W, H, 0.2)
            if c:
                store[(tr, tid)] = c
    cap.release()
    store_out = {'%s|%s' % (k[0], k[1]): {str(kk): list(vv) for kk, vv in v.items()}
                 for k, v in store.items()}
    with open(CACHE, 'w', encoding='utf-8') as f:
        json.dump({'chroma': store_out, 'same': same_pairs, 'diff': diff_pairs}, f)
    print('缓存 %d 个人帧 → %s（%d 帧解码）' % (len(store), CACHE.name, n))
    return store, same_pairs, diff_pairs


def load_cache():
    with open(CACHE, encoding='utf-8') as f:
        z = json.load(f)
    store = {}
    for kk, vv in z['chroma'].items():
        t, tid = kk.split('|')
        store[(float(t), int(tid))] = {int(k): tuple(v) for k, v in vv.items()}
    return store, z['same'], z['diff']


GROUPS = {
    '全部 17 点': list(range(17)),
    '躯干 4 点(5,6,11,12)': [5, 6, 11, 12],
    '上半身 8 点(肩肘髋)': [5, 6, 7, 8, 11, 12],
    '肩 2 点(5,6)': [5, 6],
}


def main():
    if CACHE.exists() and '--rebuild' not in sys.argv:
        store, same_pairs, diff_pairs = load_cache()
        print('用缓存 %d 个人帧' % len(store))
    else:
        store, same_pairs, diff_pairs = build_cache()

    def get(t, tid):
        return store.get((round(t, 3), tid))

    print('\n%-24s %6s %8s %8s %8s %8s %8s'
          % ('取法', 'n_same', '同人中位', '同人p90', '异人中位', '异人p10', '分离?'))
    for label, keys in GROUPS.items():
        for mc in (0.3, 0.5):
            for med in (False, True):
                same, diff = [], []
                for tid, t1, t2 in same_pairs:
                    p, q = get(t1, tid), get(t2, tid)
                    if not p or not q:
                        continue
                    r, n = angle_between(p, q, keys, use_median=med)
                    if r is not None and n >= 2:
                        same.append(r)
                for id1, id2, ts in diff_pairs:
                    p, q = get(ts, id1), get(ts, id2)
                    if not p or not q:
                        continue
                    r, n = angle_between(p, q, keys, use_median=med)
                    if r is not None and n >= 2:
                        diff.append(r)
                if len(same) < 5 or len(diff) < 5:
                    continue
                a, b = np.array(same), np.array(diff)
                tag = '中位' if med else '加权'
                print('%-24s %6d %8.1f %8.1f %8.1f %8.1f %8s  (conf≥%.1f,%s)'
                      % (label, len(a), np.median(a), np.percentile(a, 90),
                         np.median(b), np.percentile(b, 10),
                         '是' if np.percentile(a, 90) < np.percentile(b, 10) else '重叠',
                         mc, tag))

    print('\n=== 关键案例：同一人的跨断轨命中（角度差，度）===')
    keys = [5, 6, 11, 12]
    for label, keys2 in GROUPS.items():
        r, n = angle_between(get(1.667, 4), get(2.333, 5), keys2)
        if r is not None:
            print('  #4@1.667 ↔ #5@2.333（同一人） %-22s %.1f°  (%d 点)' % (label, r, n))
    print('\n=== 横向：t=2.333 那一帧，谁的色度最像 #5（也就是刚回来的这个人）===')
    for keys2 in ([5, 6, 11, 12], list(range(17))):
        print('  用 %s：' % ('躯干4点' if keys2 == [5, 6, 11, 12] else '全部17点'))
        rows2 = []
        for cand, t_c in ((4, 1.667), (1, 2.333), (2, 2.333), (3, 2.333)):
            r, n = angle_between(get(t_c, cand), get(2.333, 5), keys2)
            if r is not None:
                rows2.append((r, cand, t_c, n))
        rows2.sort()
        for r, cand, t_c, n in rows2:
            print('    #%d(@%.3f)  %.1f°  (%d 点)%s'
                  % (cand, t_c, r, n, '   ← 最小，判为同一人' if (r, cand) == (rows2[0][0], rows2[0][1]) else ''))


if __name__ == '__main__':
    main()
