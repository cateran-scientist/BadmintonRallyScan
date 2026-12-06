"""遮挡判据（图像包含度）+ 色度指纹（全帧累积均值）联合测试。

两块改动：
1. gapLimitFor：地面距离<1m → 「我最后那个框被当前帧某检测框吃掉 >=20%」。
2. 主匈牙利之后加一道二次补配：没被认领的检测 × 仍在 active 的断轨轨迹，
   用「色度指纹夹角 <= 阈值」+ 硬门 + 尺寸比 做补充配对。
   指纹 = 该轨迹**截至当前所有已观测帧**的整框竖线均值（实时可行的"全帧均值"）。

取色用 1920×1080 真实分辨率；地面单应仍用 640×360（两处不能混）。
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
import _t_fix_occ as F      # noqa: E402

VW, VH = 1920, 1080
NB = 16


def strip_of(lab, box, n=NB, trim=0.12):
    x0 = max(0, int(round(box[0]))); x1 = min(VW - 1, int(round(box[2])))
    y0 = max(0, int(round(box[1]))); y1 = min(VH - 1, int(round(box[3])))
    if x1 - x0 < 4 or y1 - y0 < 8:
        return None
    mx = int(round((x1 - x0) * trim))
    xs, xe = x0 + mx, x1 - mx
    if xe - xs < 3:
        xs, xe = x0, x1
    sub = lab[y0:y1 + 1, xs:xe + 1, 1:3].astype(np.float32)
    prof = sub.mean(axis=1) - 128.0
    yi = np.linspace(0, prof.shape[0] - 1, n)
    lo = np.floor(yi).astype(int); hi = np.minimum(lo + 1, prof.shape[0] - 1)
    fr = (yi - lo)[:, None]
    return (prof[lo] * (1 - fr) + prof[hi] * fr).astype(np.float32).reshape(-1)


def unit(v):
    """统一压成一维：strip 每个采样行有 (a,b) 两个分量，展平后 32 维。"""
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else None


def ang(v1, v2):
    if v1 is None or v2 is None:
        return None
    n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    c = float(np.dot(v1, v2) / (n1 * n2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


CACHE = ROOT / 'sig' / 'fixc_strips.npz'


def build_strips(rows, limit=170.0):
    """按帧序一一对应（rows[i] 就是第 i 帧），返回 {(i, j): unit(strip)}。"""
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        strips = {(int(k[0]), int(k[1])): v.astype(np.float32).reshape(-1)
                  for k, v in zip(z['keys'], z['vals'])}
        print('缓存取色 %d 个框' % len(strips))
        return strips
    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print('视频 fps=%.3f，pose 行数 %d' % (fps, len(rows)))
    strips = {}
    i = 0
    while i < len(rows):
        ok, fr = cap.read()
        if not ok:
            print('视频在第 %d 帧读完（pose 有 %d 行）' % (i, len(rows)))
            break
        t = i / fps
        if t > limit:
            break
        lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB)
        boxes = rows[i][1] or []
        for j, p in enumerate(boxes):
            b = p['bbox']
            s = strip_of(lab, (b[0] * VW, b[1] * VH, b[2] * VW, b[3] * VH))
            u = unit(s)
            if u is not None:
                strips[(i, j)] = u
        if i == 0:
            print('  对齐校验：视频 t=%.3f / pose t=%.3f' % (t, rows[0][0]))
        i += 1
    cap.release()
    np.savez_compressed(CACHE,
                        keys=np.array(list(strips.keys()), dtype=np.int32),
                        vals=np.array(list(strips.values()), dtype=np.float32))
    print('取色 %d 个检测框（%d 帧）→ 已缓存' % (len(strips), i))
    return strips


def track(rows, Hg, strips, occ_th=0.20, chroma_th=None, min_sn=5, stat=None,
          free_step=None, free_gapmax=None):
    active, next_id, out = [], 1, []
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
            m['strip'] = strips.get((i, j))
            infos.append(m)
        for tr in active:
            S.kf_predict(tr['kf'])

        def gl(tr):
            lb = tr['lastbox']
            if lb is not None:
                for it in infos:
                    if F.cont_ratio(lb, it['box']) >= occ_th:
                        return S.MAX_GAP_OCC
            return S.MAX_GAP

        active_now = [tr for tr in active if i - tr['last'] <= gl(tr)]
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
                        step = math.hypot(it['f'][0] - tr['z'][0],
                                          it['f'][1] - tr['z'][1])
                        size_ok = (0.5 <= (it['w'] + 1) / (tr['w'] + 1) <= 2.0 and
                                   0.5 <= (it['h'] + 1) / (tr['h'] + 1) <= 2.0)
                        if step > S.MAX_STEP * min(gap, S.MAX_GAP) + 0.05 or not size_ok:
                            C[r][c] = BIG
                        else:
                            y, Ss, d2 = S.kf_innovate(tr['kf'], it['f'])
                            C[r][c] = math.sqrt(d2) + 0.2 * step
                            pinfo[r][c] = dict(step=step, y=y, S=Ss)
                    else:
                        C[r][c] = UNMATCH if (r < nT or c < nD) else 0.0
            asg = S.hungarian(C)
            matched = set()
            for r in range(nT):
                c = asg[r]
                pc = pinfo[r][c] if 0 <= c < nD else None
                if not pc:
                    continue
                tr, it = active_now[r], infos[c]
                used[c] = True
                matched.add(tr['id'])
                S.kf_update(tr['kf'], pc['y'], pc['S'])
                tr['z'] = it['f']
                tr['w'], tr['h'], tr['last'] = it['w'], it['h'], i
                tr['lastbox'] = it['box']
                if it['strip'] is not None and tr['sn'] < 4000:
                    tr['ss'] = it['strip'].copy() if tr['ss'] is None else tr['ss'] + it['strip']
                    tr['sn'] += 1
                    tr['fp'] = unit(tr['ss'])
                cur.append((tr['id'], it))

        # ---- 二次补配：色度指纹 ----
        if chroma_th is not None:
            cands = [tr for tr in active_now
                     if i - tr['last'] >= 2 and tr['sn'] >= min_sn and tr['fp'] is not None]
            if free_gapmax is not None:
                cands = [tr for tr in cands if i - tr['last'] <= free_gapmax]
            free = [c for c in range(len(infos)) if not used[c] and infos[c]['strip'] is not None]
            pairs = []
            if stat is not None and cands and free:
                stat['n_frame_both'] = stat.get('n_frame_both', 0) + 1
                stat['n_cand'] = stat.get('n_cand', 0) + len(cands)
                stat['n_free'] = stat.get('n_free', 0) + len(free)
            for tr in cands:
                gap = i - tr['last']
                for c in free:
                    it = infos[c]
                    step = math.hypot(it['f'][0] - tr['z'][0], it['f'][1] - tr['z'][1])
                    lim = (free_step if free_step is not None
                           else S.MAX_STEP * min(gap, S.MAX_GAP) + 0.05)
                    if step > lim:
                        if stat is not None:
                            stat['n_rej_step'] = stat.get('n_rej_step', 0) + 1
                        continue
                    if not (0.5 <= (it['w'] + 1) / (tr['w'] + 1) <= 2.0 and
                            0.5 <= (it['h'] + 1) / (tr['h'] + 1) <= 2.0):
                        if stat is not None:
                            stat['n_rej_size'] = stat.get('n_rej_size', 0) + 1
                        continue
                    a = ang(tr['fp'], it['strip'])
                    if a is None:
                        continue
                    if a > chroma_th:
                        if stat is not None:
                            stat['n_rej_ang'] = stat.get('n_rej_ang', 0) + 1
                            stat.setdefault('rej_ang', []).append(round(min(a, 180), 1))
                        continue
                    pairs.append((a, tr, c))
            pairs.sort(key=lambda x: x[0])
            done_t, done_c = set(), set()
            for a, tr, c in pairs:
                if tr['id'] in done_t or c in done_c or used[c]:
                    continue
                it = infos[c]
                used[c] = True
                done_t.add(tr['id']); done_c.add(c)
                y, Ss, d2 = S.kf_innovate(tr['kf'], it['f'])
                S.kf_update(tr['kf'], y, Ss)
                gap = i - tr['last']
                tr['z'] = it['f']
                tr['w'], tr['h'], tr['last'] = it['w'], it['h'], i
                tr['lastbox'] = it['box']
                if tr['sn'] < 4000:
                    tr['ss'] = tr['ss'] + it['strip']
                    tr['sn'] += 1
                    tr['fp'] = unit(tr['ss'])
                cur.append((tr['id'], it))
                if stat is not None:
                    stat['n_fill'] = stat.get('n_fill', 0) + 1
                    stat.setdefault('fill_ang', []).append(round(a, 1))
                    stat.setdefault('fill_gap', []).append(gap)
                    stat.setdefault('fill_step', []).append(round(step, 2))

        for j, it in enumerate(infos):
            if used[j]:
                continue
            tr = {'id': next_id, 'kf': S.kf_new(it['f'][0], it['f'][1]), 'z': it['f'],
                  'w': it['w'], 'h': it['h'], 'last': i, 'lastbox': it['box'],
                  'ss': it['strip'].copy() if it['strip'] is not None else None,
                  'sn': 1 if it['strip'] is not None else 0, 'fp': it['strip']}
            next_id += 1
            active.append(tr)
            cur.append((tr['id'], it))
        for k in range(len(active) - 1, -1, -1):
            if i - active[k]['last'] > gl(active[k]):
                active.pop(k)
        out.append((t, cur))
    return out, next_id - 1


def report(tag, out, nid, stat):
    life = {}
    for _, cur in out:
        for tid, _ in cur:
            life[tid] = life.get(tid, 0) + 1
    lens = sorted(life.values(), reverse=True)
    short = sum(1 for v in lens if v <= 5)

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
    g, b = near(1.667, (1.11, 8.98)), near(2.333, (1.15, 8.89))
    same = '接回' if (g and b and g[1] == b[1]) else '换号'
    nf = stat.get('n_fill', 0)
    fa = stat.get('fill_ang', [])
    fg = stat.get('fill_gap', [])
    print('%-18s ID %3d  ≤5帧 %3d  最长 %s  %s (#%d→#%d)  补配 %3d 次'
          % (tag, nid, short, lens[:5], same,
             g[1] if g else -1, b[1] if b else -1, nf))
    if nf:
        fs = stat.get('fill_step', [])
        print('     补配角差 中位 %.0f° / p90 %.0f° | 断帧 中位 %d / p90 %d | '
              '接回位移 中位 %.2f / 最大 %.2f m'
              % (np.median(fa), np.percentile(fa, 90),
                 int(np.median(fg)), int(np.percentile(fg, 90)),
                 np.median(fs) if fs else 0, max(fs) if fs else 0))
    if stat.get('n_frame_both'):
        ra = stat.get('rej_ang', [])
        print('     诊断：候选×空检测同时存在的帧 %d，候选累计 %d，空检测累计 %d；'
              '被硬门拒 %d / 尺寸比拒 %d / 角差超阈 %d'
              % (stat['n_frame_both'], stat.get('n_cand', 0), stat.get('n_free', 0),
                 stat.get('n_rej_step', 0), stat.get('n_rej_size', 0),
                 stat.get('n_rej_ang', 0)))
        if ra:
            print('     被角差拒掉的角差：中位 %.0f° / p10 %.0f°（阈值 %.0f°）'
                  % (np.median(ra), np.percentile(ra, 10), 28.0))


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people']['ylp640']
    print('数据集：%d 帧' % len(rows))
    strips = build_strips(rows)

    st = {}
    out, nid = track(rows, Hg, strips, 0.20, None, stat=st)
    report('遮挡判据(无补偿)', out, nid, st)
    for th, fs in ((24.0, None), (24.0, 1.0), (24.0, 2.0), (24.0, 3.0)):
        st = {}
        out, nid = track(rows, Hg, strips, 0.20, th, stat=st, free_step=fs)
        tag = '色度≤%.0f° 门%s' % (th, '原样' if fs is None else '%.0fm' % fs)
        report(tag, out, nid, st)


if __name__ == '__main__':
    main()
