# -*- coding: utf-8 -*-
"""球落可行性探针：MOG2 实心前景 -> 排除人体大块 -> 白色小目标 -> 最近邻+匀速关联成轨迹。
在若干球落时刻附近跑，输出轨迹统计并可选保存带标注的帧图供肉眼核对。"""
import subprocess
import sys

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
W, H, FPS = 960, 540, 30.0
VIDEO = r'P:\tracknet\annot.mp4'


def load_window(t0, t1):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % t0, '-t', '%.3f' % (t1 - t0),
           '-i', VIDEO, '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'bgr24',
           '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    fsz = W * H * 3
    frames = []
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        frames.append(np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy())
    p.stdout.close()
    p.wait()
    return frames


def probe(t_land, pre=2.5, post=1.5, save=False):
    t0 = t_land - pre
    frames = load_window(t0, t_land + post)
    n = len(frames)
    mog = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=20, detectShadows=False)
    yy, xx = np.mgrid[0:H, 0:W]
    court = (yy > .08 * H) & (yy < .995 * H) & (xx > .02 * W) & (xx < .98 * W)
    tracks = []  # dict: pts[(t,x,y,area)], vx,vy, last_idx
    per_frame = []
    for i, bgr in enumerate(frames):
        t = t0 + i / FPS
        fg = mog.apply(bgr)
        fgk = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # 人体：实心大块
        nb, lb, sb, _ = cv2.connectedComponentsWithStats((fgk > 0).astype(np.uint8), 8)
        body = np.zeros((H, W), np.uint8)
        for j in range(1, nb):
            if sb[j, cv2.CC_STAT_AREA] >= 400:
                body[lb == j] = 1
        body = cv2.dilate(body, np.ones((25, 25), np.uint8))
        # 白色亮小目标（球），且必须在动态前景里，不能落在人体上
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        white = ((hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 150) & (fgk > 0) &
                 (body == 0) & court).astype(np.uint8)
        nc, lc, sc, cc = cv2.connectedComponentsWithStats(white, 8)
        cands = []
        for j in range(1, nc):
            a = int(sc[j, cv2.CC_STAT_AREA])
            if a < 3 or a > 260:
                continue
            x, y = float(cc[j][0]), float(cc[j][1])
            cands.append((x, y, a))
        per_frame.append((i, t, cands))
        # 关联：到上一帧轨迹末点，带匀速预测，门限 70px
        used = set()
        for tr in tracks:
            if not tr['pts'] or i - tr['last'] > 4:
                continue
            lx, ly = tr['pts'][-1][1], tr['pts'][-1][2]
            px, py = lx + tr['vx'], ly + tr['vy']
            best, bd = None, 70.0
            for k, (x, y, a) in enumerate(cands):
                if k in used:
                    continue
                d = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
                if d < bd:
                    best, bd = k, d
            if best is not None:
                x, y, a = cands[best]
                used.add(best)
                tr['vx'] = 0.6 * tr['vx'] + 0.4 * (x - lx)
                tr['vy'] = 0.6 * tr['vy'] + 0.4 * (y - ly)
                tr['pts'].append((t, x, y, a))
                tr['last'] = i
        for k, (x, y, a) in enumerate(cands):
            if k not in used:
                tracks.append({'pts': [(t, x, y, a)], 'vx': 0.0, 'vy': 0.0, 'last': i})
    # 汇总
    print('\n=== 球落 %.2f （窗口 %.2f–%.2f）===' % (t_land, t0, t_land + post))
    tracks = [tr for tr in tracks if len(tr['pts']) >= 3]
    tracks.sort(key=lambda tr: -len(tr['pts']))
    print('  候选轨迹数(>=3点): %d' % len(tracks))
    for tr in tracks[:6]:
        pts = tr['pts']
        sp = [((pts[k][1] - pts[k - 1][1]) ** 2 + (pts[k][2] - pts[k - 1][2]) ** 2) ** .5 * FPS
              for k in range(1, len(pts))]
        sp = np.array(sp)
        print('  len=%2d  t %.2f–%.2f  from(%.0f,%.0f) to(%.0f,%.0f)  v med %.0f max %.0f  末点距球落 %+.2fs' %
              (len(pts), pts[0][0], pts[-1][0], pts[0][1], pts[0][2], pts[-1][1], pts[-1][2],
               float(np.median(sp)), float(sp.max()), pts[-1][0] - t_land))
    if save:
        import os
        od = 'P:\\tracknet\\_vh_land'
        os.makedirs(od, exist_ok=True)
        for i, t, cands in per_frame:
            if abs(t - t_land) > 0.6:
                continue
            img = frames[i].copy()
            for (x, y, a) in cands:
                cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), 1)
                cv2.putText(img, '%d' % a, (int(x) + 7, int(y)), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 0, 255), 1)
            cv2.putText(img, 't=%.2f' % t, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
            cv2.imwrite(os.path.join(od, 'land_%.2f_%05.2f.png' % (t_land, t)), img)
    return tracks, per_frame


if __name__ == '__main__':
    args = sys.argv[1:]
    lands = [float(a) for a in args] if args else [12.16, 43.67]
    for tl in lands:
        probe(tl, save=True)
