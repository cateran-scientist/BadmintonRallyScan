"""诊断：为什么 #4@1.667 与 #5@2.333（同一人）的色度角差高达 56°。
逐关键点打印像素坐标、置信度、Lab a/b，并把两帧画出来看关键点落在谁身上。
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

W0, H0 = 640, 360
KP_NAMES = ['nose', 'eyeL', 'eyeR', 'earL', 'earR', 'shoL', 'shoR', 'elbL', 'elbR',
            'wriL', 'wriR', 'hipL', 'hipR', 'kneL', 'kneR', 'ankL', 'ankR']
PATCH = 2


def main():
    d = json.load(open(ROOT / 'pose_exp_results.json', encoding='utf-8'))
    Hg = rs._ground_homography(S.load_court(), W0, H0)
    rows = d['people']['ylp640']
    S.MAX_GAP_OCC = 30
    tracks, _ = S.track_rows(rows, Hg, -1, -1, verbose=False, gap_plain=8)
    by_t = {}
    for (t, cur) in tracks:
        by_t[round(t, 3)] = {tid: info for tid, info in cur}

    cap = cv2.VideoCapture(str(ROOT / 'annot.mp4'))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    want = {50: 1.667, 70: 2.333, 69: 2.300, 71: 2.367}
    frames = {}
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok or n > 75:
            break
        if n in want:
            frames[want[n]] = (fr, cv2.cvtColor(fr, cv2.COLOR_BGR2LAB))
        n += 1
    cap.release()

    def dump(t, tid):
        raw, lab = frames[t]
        info = by_t[round(t, 3)][tid]
        p = info['p']
        bbox, kpts = p['bbox'], p['kpts']
        x0, y0, x1, y1 = bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H
        print('\n=== #%d @ t=%.3f  分数 %.2f  框 [%.0f %.0f %.0f %.0f] %.0fx%.0f ==='
              % (tid, t, info['score'], x0, y0, x1, y1, x1 - x0, y1 - y0))
        print('  %-5s %8s %8s %5s %7s %7s' % ('kp', 'px', 'py', 'conf', 'a', 'b'))
        for k in range(17):
            x, y, c = kpts[k][0] * W, kpts[k][1] * H, kpts[k][2]
            xi, yi = int(round(x)), int(round(y))
            if not (PATCH <= xi < W - PATCH and PATCH <= yi < H - PATCH):
                continue
            pt = lab[yi - PATCH:yi + PATCH + 1, xi - PATCH:xi + PATCH + 1]
            a = float(np.median(pt[:, :, 1])) - 128.0
            b = float(np.median(pt[:, :, 2])) - 128.0
            inside = (x0 <= x <= x1 and y0 <= y <= y1)
            print('  %-5s %8.0f %8.0f %5.2f %7.1f %7.1f %s'
                  % (KP_NAMES[k], x, y, c, a, b, '' if inside else ' ←框外'))
        # 画图
        img = raw.copy()
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 255, 255), 2)
        for k in range(17):
            x, y, c = kpts[k][0] * W, kpts[k][1] * H, kpts[k][2]
            if c < 0.3:
                continue
            col = (0, 255, 0) if (x0 <= x * W / W * 1 if False else True) else (0, 0, 255)
            cv2.circle(img, (int(x), int(y)), 4, (0, 255, 0), -1)
            cv2.putText(img, str(k), (int(x) + 5, int(y) - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        pad = 40
        cx0 = max(0, int(x0) - pad); cy0 = max(0, int(y0) - pad)
        cx1 = min(W, int(x1) + pad); cy1 = min(H, int(y1) + pad)
        crop = img[cy0:cy1, cx0:cx1]
        crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        out = ROOT / '.screenshots' / ('chroma_%d_%d.png' % (tid, int(t * 1000)))
        out.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(out), crop)
        print('  截图 %s' % out)

    dump(1.667, 4)
    dump(2.333, 5)
    dump(1.667, 2)


if __name__ == '__main__':
    main()
