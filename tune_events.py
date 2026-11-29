import csv, itertools, numpy as np, cv2, sys
FPS = 30

def load(p):
    r = list(csv.DictReader(open(p)))
    v = np.array([int(x['Visibility']) for x in r], bool)
    x = np.array([float(x['X']) for x in r]); y = np.array([float(x['Y']) for x in r])
    return v, x, y

def gaps(v):
    return np.diff(np.where(v)[0])

def build(v, x, y, max_gap_frames, gate_px):
    n = len(v)
    px = np.full(n, np.nan); py = np.full(n, np.nan)
    lasti = None
    for i in range(n):
        if not v[i]:
            continue
        if lasti is None:
            px[i], py[i] = x[i], y[i]; lasti = i; continue
        if i - lasti > max_gap_frames:      # 断轨太久，重新起轨
            px[i], py[i] = x[i], y[i]; lasti = i; continue
        d = np.hypot(x[i]-px[lasti], y[i]-py[lasti]) / (i-lasti)
        if d <= gate_px:
            px[i], py[i] = x[i], y[i]; lasti = i
    return px, py

def hits(vx, vy, ang_th, sp_th, minsep):
    sp = np.hypot(vx, vy)
    out = []
    for i in range(2, len(vx)-2):
        a = np.array([vx[i-2], vy[i-2]]); b = np.array([vx[i+2], vy[i+2]])
        if np.isnan(a).any() or np.isnan(b).any(): continue
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < sp_th or nb < sp_th: continue
        cos = float(np.clip((a@b)/(na*nb), -1, 1))
        if np.degrees(np.arccos(cos)) >= ang_th:
            if out and i - out[-1] <= minsep: continue
            out.append(i)
    return out

def vel(px, py):
    vx = np.full_like(px, np.nan); vy = np.full_like(py, np.nan)
    d = np.where(~np.isnan(px))[0]
    for a, b in zip(d[:-1], d[1:]):
        k = b - a
        vx[b] = (px[b]-px[a])*FPS/k; vy[b] = (py[b]-py[a])*FPS/k
    return vx, vy

def rallies(h, gap_s):
    segs, cur = [], []
    for i in h:
        if cur and (i-cur[-1])/FPS > gap_s: segs.append(cur); cur = []
        cur.append(i)
    if cur: segs.append(cur)
    return [s for s in segs if len(s) >= 2]

v, x, y = load(r'P:\tracknet\pred\pilot3min_ball.csv')
print('可见率', round(float(v.mean(), ), 3) if False else round(v.mean(), 3))
for mg, gate, ang, sp, sep, rgap in itertools.product([3, 6], [200, 320], [120, 140], [150, 250], [8, 12], [2.5, 4.0]):
    px, py = build(v, x, y, mg, gate)
    vx, vy = vel(px, py)
    h = hits(vx, vy, ang, sp, sep)
    rs = rallies(h, rgap)
    durs = [(s[-1]-s[0])/FPS for s in rs]
    print(f'gap{mg} gate{gate} ang{ang} sp{sp} sep{sep} rgap{rgap} -> 击球{len(h)} 回合{len(rs)} 拍数{[len(s) for s in rs]}')
