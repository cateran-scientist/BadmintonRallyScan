"""对 TrackNet 检测点做"像不像球"的逐帧校验，再输出过滤后的 CSV。

校验逻辑（在 ROI + CLAHE 图上做）：
1) 局部背景差：与全片中值背景比较，检测点邻域须有显著变化（排除墙面接缝/灯带等静态高对比结构）
2) 小球形状：邻域内高亮连通域面积在 [4, 260] px（ROI 尺度），且长宽比不过分（排除整条灯管、白线）
"""
import argparse, csv
import cv2, numpy as np

ROI = (0.0, 0.26, 0.78, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--bright', type=int, default=170)
    ap.add_argument('--diff', type=int, default=28)
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    W = int(cap.get(3)); H = int(cap.get(4)); N = int(cap.get(7))
    x0, y0, x1, y1 = int(ROI[0] * W), int(ROI[1] * H), int(ROI[2] * W), int(ROI[3] * H)
    rw, rh = x1 - x0, y1 - y0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # 中值背景（稀疏采样）
    samples = []
    for k in range(25):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(N * (k + 0.5) / 25))
        ok, fr = cap.read()
        if ok:
            samples.append(cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
    bg = np.median(np.stack(samples), axis=0).astype(np.uint8)

    rows = list(csv.DictReader(open(a.csv)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out = []
    kept = 0
    for i, r in enumerate(rows):
        ok, fr = cap.read()
        if not ok:
            break
        v = int(r['Visibility'])
        if not v:
            r['Visibility'] = '0'
            out.append(r)
            continue
        bx = int(round(float(r['X']) - x0)); by = int(round(float(r['Y']) - y0))
        if not (0 <= bx < rw and 0 <= by < rh):
            r['Visibility'] = '0'
            out.append(r)
            continue
        g = clahe.apply(cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY))
        half = 26
        bx0, bx1 = max(0, bx - half), min(rw, bx + half)
        by0, by1 = max(0, by - half), min(rh, by + half)
        patch = g[by0:by1, bx0:bx1]
        bpatch = bg[by0:by1, bx0:bx1]
        diff = np.abs(patch.astype(np.int16) - bpatch.astype(np.int16))
        moved = int((diff > a.diff).sum())
        _, mask = cv2.threshold(patch, a.bright, 255, cv2.THRESH_BINARY)
        # 只看靠近中心的高亮小块
        cy, cx = by - by0, bx - bx0
        mask2 = np.zeros_like(mask)
        rr = 16
        mask2[max(0, cy - rr):cy + rr, max(0, cx - rr):cx + rr] = mask[max(0, cy - rr):cy + rr, max(0, cx - rr):cx + rr]
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask2, 8)
        good = False
        if n > 1:
            for j in range(1, n):
                area = stats[j, cv2.CC_STAT_AREA]
                w = stats[j, cv2.CC_STAT_WIDTH]; hh = stats[j, cv2.CC_STAT_HEIGHT]
                if not (4 <= area <= 260):
                    continue
                if max(w, hh) / max(1, min(w, hh)) > 4.0:
                    continue
                d = np.hypot(cent[j][0] - cx, cent[j][1] - cy)
                if d > 20:
                    continue
                good = True
                break
        if moved < 12:
            good = False
        if good:
            kept += 1
        else:
            r['Visibility'] = '0'
        out.append(r)

    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['Frame', 'Visibility', 'X', 'Y'])
        w.writeheader()
        w.writerows(out)
    print(f'保留 {kept} / 原检测 {sum(1 for r in rows if int(r["Visibility"]))} 帧')


if __name__ == '__main__':
    main()
