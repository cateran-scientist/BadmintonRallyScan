"""A 方案：轨迹后处理（卡尔曼预测 + 门限 + 断轨重建 + 击球/回合判定）

输入：TrackNet 逐帧检测 CSV（Frame,Visibility,X,Y，30fps）
输出：清洗后的轨迹统计、回合表、叠加视频

关键改进
1) 卡尔曼（匀速模型）预测下一帧位置，超出 3σ 门限的检测直接丢弃（压制背景误检与跨场跳线）
2) 丢帧期间只外推不超过 10 帧，之后判为断轨；重新起轨需连续 3 帧一致
3) 击球只在"前后两侧都是实测点"的轨迹上判方向反转，避免插值造成的假反转
4) 回合按击球聚集（间隔 > 3.5s 断段），并要求至少 3 拍
"""
import argparse, csv, os
import numpy as np, cv2

FPS = 30


class KF:
    def __init__(self, p, meas_sigma=45.0, acc=900.0):
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        self.Q = np.eye(4) * acc * 1e-2
        self.R = np.eye(2) * meas_sigma ** 2
        self.x = np.array([p[0], p[1], 0, 0], float)
        self.P = np.eye(4) * (meas_sigma ** 2)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]

    def gate(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        d = z - self.x[:2]
        m = float(d @ np.linalg.solve(S, d))
        return m  # 马氏距离平方，~chi2(2)，门限 11.8 ≈ 3σ

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.x[:2])
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2]


def track(v, x, y, gate_chi=11.8, max_coast=10, reacquire=3, revert=True):
    n = len(v)
    px = np.full(n, np.nan); py = np.full(n, np.nan); meas = np.zeros(n, bool)
    kf = None; miss = 0; cand = []
    for i in range(n):
        if not v[i]:
            if kf is not None:
                p = kf.predict(); miss += 1
                if miss <= max_coast:
                    px[i], py[i] = p[0], p[1]     # 外推（非实测）
                else:
                    kf = None; miss = 0
            continue
        z = np.array([x[i], y[i]], float)
        if kf is None:
            cand.append(z)
            if len(cand) > reacquire:
                cand.pop(0)
            if len(cand) >= reacquire and np.max(np.linalg.norm(np.diff(np.stack(cand), axis=0), axis=1)) < 220:
                kf = KF(cand[0]); px[i], py[i] = cand[-1]; meas[i] = True
            continue
        m = kf.gate(z)
        if m <= gate_chi:
            p = kf.update(z)
            px[i], py[i] = p[0], p[1]; meas[i] = True; miss = 0
        else:
            p = kf.predict(); miss += 1
            if miss > max_coast:
                kf = None; miss = 0
            else:
                px[i], py[i] = p[0], p[1]
    return px, py, meas


def velocity(px, py):
    vx = np.full_like(px, np.nan); vy = np.full_like(py, np.nan)
    for i in range(1, len(px)):
        if not (np.isnan(px[i]) or np.isnan(px[i - 1])):
            vx[i] = (px[i] - px[i - 1]) * FPS / FPS       # 已是逐帧
            vy[i] = (py[i] - py[i - 1]) * FPS / FPS
    return vx, vy


def find_hits(px, py, meas, win=6, ang_th=110, sp_th=90, min_sep=6):
    n = len(px)
    hits = []
    for i in range(win, n - win):
        if not (meas[i - win] and meas[i + win] and meas[i]):
            continue
        a = np.array([px[i] - px[i - win], py[i] - py[i - win]]) * FPS / win
        b = np.array([px[i + win] - px[i], py[i + win] - py[i]]) * FPS / win
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < sp_th or nb < sp_th:
            continue
        cos = float(np.clip(a @ b / (na * nb), -1, 1))
        if np.degrees(np.arccos(cos)) >= ang_th:
            if hits and i - hits[-1] < min_sep:
                continue
            hits.append(i)
    return hits


def to_rallies(hits, n, gap_s=3.5, min_shots=3):
    segs, cur = [], []
    for i in hits:
        if cur and (i - cur[-1]) / FPS > gap_s:
            segs.append(cur); cur = []
        cur.append(i)
    if cur: segs.append(cur)
    out = []
    for s in segs:
        if len(s) < min_shots:
            continue
        out.append(dict(i0=max(0, s[0] - 30), i1=min(n - 1, s[-1] + 30), hits=s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--video', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--overlay', action='store_true')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv)))
    v = np.array([int(r['Visibility']) for r in rows], bool)
    x = np.array([float(r['X']) for r in rows]); y = np.array([float(r['Y']) for r in rows])

    px, py, meas = track(v, x, y)
    hits = find_hits(px, py, meas)
    rs = to_rallies(hits, len(px))
    track_len = int(np.sum(~np.isnan(px)))
    print(f'原始可见 {v.sum()} 帧；卡尔曼后轨迹 {track_len} 帧（实测 {int(meas.sum())}）；击球 {len(hits)}；回合 {len(rs)}')
    for k, r in enumerate(rs, 1):
        print(f'  回合{k:02d}  {a.t0 + r["i0"]/FPS:7.1f}-{a.t0 + r["i1"]/FPS:7.1f}s  '
              f'时长 {(r["i1"]-r["i0"])/FPS:5.1f}s  拍数 {len(r["hits"])}')

    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, 'rallies_A.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(['rally', 'start_s', 'end_s', 'dur_s', 'shots', 'hit_times'])
        for k, r in enumerate(rs, 1):
            w.writerow([k, round(a.t0 + r['i0'] / FPS, 2), round(a.t0 + r['i1'] / FPS, 2),
                        round((r['i1'] - r['i0']) / FPS, 2), len(r['hits']),
                        '|'.join(f'{a.t0 + h/FPS:.2f}' for h in r['hits'])])

    if a.overlay:
        cap = cv2.VideoCapture(a.video)
        wv, hv = int(cap.get(3)), int(cap.get(4))
        fps = cap.get(cv2.CAP_PROP_FPS) or FPS
        out = cv2.VideoWriter(os.path.join(a.outdir, 'overlay_A_raw.mp4'),
                              cv2.VideoWriter_fourcc(*'mp4v'), fps, (wv, hv))
        hit_set = set(hits)
        rmap = {}
        for k, r in enumerate(rs, 1):
            for i in range(r['i0'], r['i1'] + 1):
                rmap[i] = (k, r)
        trail = []
        for i in range(len(px)):
            ok, fr = cap.read()
            if not ok:
                break
            if not np.isnan(px[i]):
                trail.append((int(px[i]), int(py[i])))
            trail = trail[-18:]
            for j in range(1, len(trail)):
                cv2.line(fr, trail[j - 1], trail[j], (0, 255, 255), 2)
            if i in hit_set and not np.isnan(px[i]):
                cv2.circle(fr, (int(px[i]), int(py[i])), 16, (0, 0, 255), 3)
            if i in rmap:
                k, r = rmap[i]
                cv2.putText(fr, f'R{k} shots {len(r["hits"])}', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
            else:
                cv2.putText(fr, 'dead', (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (170, 170, 170), 2)
            out.write(fr)
        out.release(); cap.release()
        print('overlay ->', os.path.join(a.outdir, 'overlay_A_raw.mp4'))


if __name__ == '__main__':
    main()
