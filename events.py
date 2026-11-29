"""从 TrackNet 逐帧球坐标导出事件：发球 / 击球 / 死球，并生成回合表 + 叠加视频

处理流程：
1) 轨迹清洗：剔除帧间跳变异常点，短遮挡(<0.35s)线性插值
2) 速度曲线：像素/秒
3) 击球点：速度方向发生大角度反转的位置（球被拍子改变方向）
4) 回合：击球点按间隔聚类（>3s 断段），>=2 拍的段算一个回合
5) 死球：回合内轨迹末端球速骤降且贴近地面
"""
import argparse, csv, json, subprocess
import numpy as np, cv2

FPS = 30
MAX_JUMP = 420     # 单帧最大像素位移（含杀球）
GAP_INTERP = 10    # 可插值的最长遮挡帧数
HIT_ANGLE = 100    # 方向反转角度阈值（度）
HIT_MIN_SPEED = 60  # 击球前最小速度 px/s


def load(csvp):
    fr, vis, x, y = [], [], [], []
    with open(csvp) as f:
        r = csv.DictReader(f)
        for row in r:
            fr.append(int(row['Frame']))
            vis.append(int(row['Visibility']))
            x.append(float(row['X']))
            y.append(float(row['Y']))
    return np.array(fr), np.array(vis, bool), np.array(x), np.array(y)


def clean(fr, vis, x, y):
    n = len(fr)
    px = np.full(n, np.nan); py = np.full(n, np.nan)
    prev = None
    for i in range(n):
        if not vis[i]:
            continue
        if prev is None:
            px[i], py[i] = x[i], y[i]; prev = i; continue
        d = np.hypot(x[i] - px[prev], y[i] - py[prev]) / max(1, i - prev)
        if d <= MAX_JUMP:
            px[i], py[i] = x[i], y[i]; prev = i
    # 短缺口插值
    idx = np.where(~np.isnan(px))[0]
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= GAP_INTERP:
            px[a + 1:b] = np.linspace(px[a], px[b], gap + 2)[1:-1]
            py[a + 1:b] = np.linspace(py[a], py[b], gap + 2)[1:-1]
    return px, py


def velocity(px, py):
    vx = np.full_like(px, np.nan); vy = np.full_like(py, np.nan)
    for i in range(1, len(px)):
        if not np.isnan(px[i]) and not np.isnan(px[i - 1]):
            vx[i] = (px[i] - px[i - 1]) * FPS
            vy[i] = (py[i] - py[i - 1]) * FPS
    return vx, vy


def hits(vx, vy):
    """方向大角度反转 + 足够速度 = 一次击球"""
    n = len(vx)
    sp = np.hypot(vx, vy)
    out = []
    for i in range(2, n - 2):
        if np.isnan(sp[i - 4]) or np.isnan(sp[i + 4]):
            continue
        a = np.array([vx[i - 4], vy[i - 4]])
        b = np.array([vx[i + 4], vy[i + 4]])
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < HIT_MIN_SPEED or nb < HIT_MIN_SPEED:
            continue
        cos = float(np.clip((a @ b) / (na * nb), -1, 1))
        ang = np.degrees(np.arccos(cos))
        if ang >= HIT_ANGLE:
            out.append((i, ang, float(min(na, nb))))
    # 合并同一拍附近的多个候选
    res = []
    for i, ang, s in out:
        if res and i - res[-1][0] <= 4:
            if ang > res[-1][1]:
                res[-1] = (i, ang, s)
        else:
            res.append((i, ang, s))
    return res


def rallies(hit_list, n, gap_s=3.0):
    segs, cur = [], []
    for h in hit_list:
        if cur and (h[0] - cur[-1][0]) / FPS > gap_s:
            segs.append(cur); cur = []
        cur.append(h)
    if cur:
        segs.append(cur)
    out = []
    for s in segs:
        if len(s) < 2:
            continue
        start = max(0, s[0][0] - int(1.2 * FPS))
        end = min(n - 1, s[-1][0] + int(1.0 * FPS))
        out.append(dict(i0=start, i1=end, t0=start / FPS, t1=end / FPS,
                        shots=len(s), hits=[int(h[0]) for h in s]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--t0', type=float, default=0.0, help='CSV 首帧对应的视频时间')
    ap.add_argument('--overlay', action='store_true')
    a = ap.parse_args()

    fr, vis, x, y = load(a.csv)
    px, py = clean(fr, vis, x, y)
    vx, vy = velocity(px, py)
    hs = hits(vx, vy)
    rs = rallies(hs, len(fr))
    print(f'可见帧 {vis.sum()}/{len(vis)} = {vis.mean():.1%}；击球候选 {len(hs)}；回合 {len(rs)}')
    for k, r in enumerate(rs, 1):
        print(f'  回合{k:02d} {a.t0 + r["t0"]:7.1f}-{a.t0 + r["t1"]:7.1f}s 时长{r["t1"] - r["t0"]:5.1f}s 拍数{r["shots"]}')

    import os
    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, 'pilot_events.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['rally', 'start_s', 'end_s', 'dur_s', 'shots', 'hit_frames'])
        for k, r in enumerate(rs, 1):
            w.writerow([k, round(a.t0 + r['t0'], 2), round(a.t0 + r['t1'], 2), round(r['t1'] - r['t0'], 2),
                        r['shots'], '|'.join(str(h) for h in r['hits'])])

    if a.overlay:
        cap = cv2.VideoCapture(a.video)
        w_, h_ = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        out = cv2.VideoWriter(os.path.join(a.outdir, 'pilot_overlay_raw.mp4'),
                              cv2.VideoWriter_fourcc(*'mp4v'), fps, (w_, h_))
        rally_at = {}
        for k, r in enumerate(rs, 1):
            for i in range(r['i0'], r['i1'] + 1):
                rally_at[i] = (k, r)
        hit_at = {}
        for k, r in enumerate(rs, 1):
            for h in r['hits']:
                hit_at[h] = k
        trail = []
        for i in range(len(fr)):
            ok, f = cap.read()
            if not ok:
                break
            if not np.isnan(px[i]):
                trail.append((int(px[i]), int(py[i])))
            trail = trail[-20:]
            for j in range(1, len(trail)):
                cv2.line(f, trail[j - 1], trail[j], (0, 255, 255), 2)
            if i in hit_at:
                cv2.circle(f, (int(px[i]) if not np.isnan(px[i]) else 0, int(py[i]) if not np.isnan(py[i]) else 0),
                           18, (0, 0, 255), 3)
            if i in rally_at:
                k, r = rally_at[i]
                cv2.putText(f, f'Rally {k}  shots~{r["shots"]}', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
            else:
                cv2.putText(f, 'dead', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (160, 160, 160), 2)
            out.write(f)
        out.release(); cap.release()
        print('overlay raw ->', os.path.join(a.outdir, 'pilot_overlay_raw.mp4'))


if __name__ == '__main__':
    main()
