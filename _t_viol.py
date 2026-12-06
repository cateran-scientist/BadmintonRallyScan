"""临时分析（只读 pose_exp_results.json）：查「画面点没动，却亮红大点」的原因。

红大点 = trackRows() 里 `viol` 为真的标记，判据是
    viol = step > MAX_STEP*gap      (MAX_STEP=0.40 m/帧)
其中 step 用的是**原始**脚点投影到地面的米制距离（it.f 对 tr.z）。
而画面上画的是**按 ID 平滑后**的脚点。

本脚本把两套坐标都打出来，并统计「viol 为真但平滑后几乎没动」的比例。
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_server as A           # noqa: E402
import _t_gap_story as S          # noqa: E402
import rally_stream as rs         # noqa: E402
from _t_foot_v3_track import new_foot, old_foot   # noqa: E402

W, H = 1920.0, 1080.0
VAR = 'ylp640_320'
T_FOCUS = 12.23


def track_rows(rows, Hg, footfn):
    """index.html::trackRows 的逐行移植，额外记录 viol / step / gap。"""
    active, next_id, out = [], 1, []
    for i, row in enumerate(rows):
        infos = []
        for p in (row[1] or []):
            b, kp = p['bbox'], p.get('kpts')
            if not b or len(b) < 4:
                continue
            fx, fy = footfn(b, kp)
            q = S.proj(Hg, fx * W, fy * H)
            if q is None or not all(map(math.isfinite, q)):
                continue
            if q[0] < -12 or q[0] > 18 or q[1] < -12 or q[1] > 26:
                continue
            bx = (b[0] * W, b[1] * H, b[2] * W, b[3] * H)
            infos.append(dict(f=q, ix=fx, iy=fy, w=(b[2] - b[0]) * 640,
                              h=(b[3] - b[1]) * 360, box=bx, p=p))

        def gap_limit(tr):
            lb = tr.get('lastbox')
            if lb is not None:
                for it in infos:
                    if _cont(lb, it['box']) >= 0.20:
                        return S.MAX_GAP_OCC
            return S.MAX_GAP

        for tr in active:
            S.kf_predict(tr['kf'])
        active_now = [tr for tr in active if i - tr['last'] <= gap_limit(tr)]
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
                            pinfo[r][c] = dict(step=step, gap=gap, y=y, S=Ss)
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
                tr['z'], tr['w'], tr['h'], tr['last'] = it['f'], it['w'], it['h'], i
                tr['lastbox'] = it['box']
                viol = pc['step'] > S.MAX_STEP * pc['gap'] + 1e-9
                cur.append(dict(id=tr['id'], ix=it['ix'], iy=it['iy'], f=it['f'],
                                viol=viol, step=pc['step'], gap=pc['gap']))
        for j, it in enumerate(infos):
            if used[j]:
                continue
            tr = dict(id=next_id, kf=S.kf_new(it['f'][0], it['f'][1]), z=it['f'],
                      w=it['w'], h=it['h'], last=i, lastbox=it['box'])
            next_id += 1
            active.append(tr)
            cur.append(dict(id=tr['id'], ix=it['ix'], iy=it['iy'], f=it['f'],
                            viol=False, step=0.0, gap=0))
        for k in range(len(active) - 1, -1, -1):
            if i - active[k]['last'] > gap_limit(active[k]):
                active.pop(k)
        out.append((row[0], cur))
    return out


def _inter(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if (w > 0 and h > 0) else 0.0


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _cont(small, big):
    Aa = _area(small)
    return _inter(small, big) / Aa if Aa > 0 else 0.0


def smooth_by_id(tracks, K=3):
    """前端 smoothTracksById 复刻：按 ID、居中三角权、断帧不跨，作用于 ix/iy。"""
    WT = [K + 1 - abs(k) for k in range(-K, K + 1)]
    by = {}
    for i, (_t, cur) in enumerate(tracks):
        for e in cur:
            by.setdefault(e['id'], {})[i] = (e['ix'], e['iy'])
    out = []
    for i, (t, cur) in enumerate(tracks):
        nc = []
        for e in cur:
            m = by[e['id']]
            sx = sy = sw = 0.0
            for k in range(-K, K + 1):
                q = m.get(i + k)
                if not q:
                    continue
                w = WT[k + K]
                sx += q[0] * w
                sy += q[1] * w
                sw += w
            d = dict(e)
            if sw > 0:
                d['sx'], d['sy'] = sx / sw, sy / sw
            else:
                d['sx'], d['sy'] = e['ix'], e['iy']
            nc.append(d)
        out.append((t, nc))
    return out


def main():
    d = json.load(open('pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), S.W, S.H)
    rows = d['people'][VAR]
    raw_tr = track_rows(rows, Hg, new_foot)
    sm_tr = smooth_by_id(raw_tr, 3)

    # 全局：viol 为真的帧里，平滑后画面位移有多小
    px_moved, gm_step = [], []
    for i in range(1, len(sm_tr)):
        pa = {e['id']: e for e in sm_tr[i - 1][1]}
        ra = {e['id']: e for e in raw_tr[i - 1][1]}
        for e in sm_tr[i][1]:
            if not e['viol']:
                continue
            p = pa.get(e['id'])
            r = ra.get(e['id'])
            if not p or not r:
                continue
            px_moved.append(math.hypot(e['sx'] - p['sx'], e['sy'] - p['sy']) * W)
            gm_step.append(e['step'])
    n_v = len(px_moved)
    nv = sum(1 for e, _ in zip(sm_tr, [None]) for e in e[1] if e['viol'])
    n_viol_total = sum(1 for _t, cur in raw_tr for e in cur if e['viol'])
    n_boxes = sum(len(cur) for _t, cur in raw_tr)
    print('%s：总框 %d，viol 帧次 %d（%.2f%%）' % (VAR, n_boxes, n_viol_total,
                                                100.0 * n_viol_total / n_boxes))
    if px_moved:
        v = sorted(px_moved)
        print('viol 帧次的「平滑后画面位移」：中位 %.2f px，p25 %.2f，p75 %.2f，最大 %.2f'
              % (v[n_v // 2], v[n_v // 4], v[3 * n_v // 4], v[-1]))
        print('  其中画面位移 < 2 px 的占 %.1f%%；< 5 px 的占 %.1f%%'
              % (100.0 * sum(1 for x in v if x < 2) / n_v,
                 100.0 * sum(1 for x in v if x < 5) / n_v))
        g = sorted(gm_step)
        print('viol 帧次的地面原始 step：中位 %.3f m，p25 %.3f，p75 %.3f'
              % (g[n_v // 2], g[n_v // 4], g[3 * n_v // 4]))

    # 焦点帧
    idx = min(range(len(raw_tr)), key=lambda i: abs(raw_tr[i][0] - T_FOCUS))
    print('\n焦点帧 t=%.4f s（第 %d 帧）' % (raw_tr[idx][0], idx))
    byraw = {e['id']: e for e in raw_tr[idx][1]}
    byraw_p = {e['id']: e for e in raw_tr[idx - 1][1]}
    bysm = {e['id']: e for e in sm_tr[idx][1]}
    bysm_p = {e['id']: e for e in sm_tr[idx - 1][1]}
    print('%-4s %8s %8s %8s %8s %8s %6s %6s' %
          ('ID', 'raw_x_px', 'raw_y_px', 'sm_x_px', 'sm_y_px', 'sm移px', 'step_m', 'viol'))
    for tid in sorted(byraw):
        e, p, s, sp = byraw[tid], byraw_p.get(tid), bysm[tid], bysm_p.get(tid)
        mv = math.hypot(s['sx'] - sp['sx'], s['sy'] - sp['sy']) * W if sp else float('nan')
        print('%-4d %8.1f %8.1f %8.1f %8.1f %8.2f %6.3f %6s'
              % (tid, e['ix'] * W, e['iy'] * H, s['sx'] * W, s['sy'] * H,
                 mv, e['step'], 'YES' if e['viol'] else ''))

    # #8 前后 8 帧逐帧
    TID = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print('\n#%d 逐帧（t, raw 像素, 平滑像素, 平滑画面位移, 地面 step, gap, viol, 是否当前帧有它）'
          % TID)
    print('%-8s %14s %14s %7s %7s %5s %5s' %
          ('t', 'raw(px)', 'sm(px)', 'sm移px', 'step_m', 'gap', 'viol'))
    for i in range(max(0, idx - 8), min(len(raw_tr), idx + 9)):
        e = next((q for q in raw_tr[i][1] if q['id'] == TID), None)
        s = next((q for q in sm_tr[i][1] if q['id'] == TID), None)
        sp = next((q for q in sm_tr[i - 1][1] if q['id'] == TID), None) if i > 0 else None
        if not e or not s:
            print('%-8.4f %14s %14s' % (raw_tr[i][0], '(无)', '(无)'))
            continue
        mv = math.hypot(s['sx'] - sp['sx'], s['sy'] - sp['sy']) * W if sp else float('nan')
        mark = ' <<<' if i == idx else ''
        print('%-8.4f %6.1f,%6.1f %6.1f,%6.1f %7.2f %7.3f %5d %5s%s'
              % (raw_tr[i][0], e['ix'] * W, e['iy'] * H, s['sx'] * W, s['sy'] * H,
                 mv, e['step'], e['gap'], 'YES' if e['viol'] else '', mark))


if __name__ == '__main__':
    main()
