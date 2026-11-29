"""静态结构排除：逐帧顺序解码，判断检测点位置上"当前帧有亮小球、上一帧同位置没有"。

真正的羽毛球速度很快，上一帧几乎不会停在同一像素位置；
墙缝、灯带、白线这类静态高对比结构会一直亮在那，直接拒掉。
"""
import argparse, csv
import cv2, numpy as np


def blob(g, cx, cy, bright, rad=18):
    y0, y1 = max(0, cy - rad), min(g.shape[0], cy + rad)
    x0, x1 = max(0, cx - rad), min(g.shape[1], cx + rad)
    p = g[y0:y1, x0:x1]
    if p.size == 0:
        return None, 0
    _, m = cv2.threshold(p, bright, 255, cv2.THRESH_BINARY)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    best = None
    for j in range(1, n):
        a = st[j, cv2.CC_STAT_AREA]
        w, hh = st[j, cv2.CC_STAT_WIDTH], st[j, cv2.CC_STAT_HEIGHT]
        if not (3 <= a <= 400):
            continue
        if max(w, hh) / max(1, min(w, hh)) > 4.5:
            continue
        d = np.hypot(cen[j][0] + x0 - cx, cen[j][1] + y0 - cy)
        if d > 22:
            continue
        if best is None or a > best:
            best = a
    return p, (best or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bright', type=int, default=175)
    ap.add_argument('--drop', type=int, default=35)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv)))
    cap = cv2.VideoCapture(a.video)
    prev1 = None; prev2 = None
    kept = tot = 0
    out = []
    for i, r in enumerate(rows):
        ok, fr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        if int(r['Visibility']):
            tot += 1
            cx, cy = int(round(float(r['X']))), int(round(float(r['Y'])))
            _, area = blob(g, cx, cy, a.bright)
            okb = area > 0
            # 上一帧同位置是否也有亮块
            prevbright = 0
            if prev1 is not None:
                p = prev1[max(0, cy - 9):cy + 9, max(0, cx - 9):cx + 9]
                if p.size:
                    prevbright = int(p.max())
            # 与上一帧同位置的差异
            dm = 0
            if prev1 is not None:
                p1 = prev1[max(0, cy - 6):cy + 6, max(0, cx - 6):cx + 6]
                p0 = g[max(0, cy - 6):cy + 6, max(0, cx - 6):cx + 6]
                if p1.shape == p0.shape and p0.size:
                    dm = int(np.abs(p0.astype(np.int16) - p1.astype(np.int16)).max())
            good = okb and (prevbright < a.bright - a.drop or dm >= a.drop)
            if good:
                kept += 1
            else:
                r['Visibility'] = '0'
        out.append(r)
        prev2 = prev1; prev1 = g

    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['Frame', 'Visibility', 'X', 'Y'])
        w.writeheader(); w.writerows(out)
    print(f'保留 {kept} / 检测 {tot} 帧 ({100*kept/max(1,tot):.1f}%)')


if __name__ == '__main__':
    main()
