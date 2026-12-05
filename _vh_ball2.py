# -*- coding: utf-8 -*-
"""全分辨率追球 v2：白色小斑块 + 隔离度（周围不能是大片白，排除球衣/鞋）
+ 运动（与静态背景差）+ 人体大块排除，再做匀速关联。
用法: python _vh_ball2.py 12.16 43.67"""
import os
import subprocess
import sys

import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
W, H, FPS = 1920, 1080, 30.0
VIDEO = r'P:\tracknet\annot.mp4'
OUT = r'P:\tracknet\_vh_land'


def gen(t0, t1, fps=30.0):
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % t0, '-t', '%.3f' % (t1 - t0),
           '-i', VIDEO, '-vf', 'fps=%g' % fps, '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    fsz = W * H * 3
    try:
        while True:
            raw = p.stdout.read(fsz)
            if len(raw) < fsz:
                break
            yield np.frombuffer(raw, np.uint8).reshape(H, W, 3).copy()
    finally:
        p.stdout.close()
        p.wait()


def white_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 135)).astype(np.uint8)


def probe(t_land, pre=2.2, post=0.9):
    t0 = t_land - pre
    print('\n=== 球落 %.2f ===' % t_land)
    # 静态背景：落地前 8s 内每 2s 取一帧
    bgs = list(gen(max(0, t_land - 8), max(0, t_land - 1.5), fps=0.5))
    bg = np.median(np.stack(bgs), axis=0).astype(np.uint8)
    bgwhite = white_mask(bg)
    print('  背景帧 %d' % len(bgs))
    tracks = []
    saved = []
    for i, bgr in enumerate(gen(t0, t_land + post)):
        t = t0 + i / FPS
        wm = white_mask(bgr)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
        dif = cv2.absdiff(g, gb)
        # 运动前景（与静态背景差异大）
        fg = (dif > 18).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        nf, lf, sf, cf = cv2.connectedComponentsWithStats(fg, 8)
        person = np.zeros((H, W), np.uint8)
        people = []
        for j in range(1, nf):
            if sf[j, cv2.CC_STAT_AREA] > 9000:
                person[lf == j] = 1
                x, y = sf[j, cv2.CC_STAT_LEFT], sf[j, cv2.CC_STAT_TOP]
                w, hh = sf[j, cv2.CC_STAT_WIDTH], sf[j, cv2.CC_STAT_HEIGHT]
                people.append((x - 20, y - 20, x + w + 20, y + hh + 20))
        # 白色连通块 -> 小球候选
        nm, lm, sm, cm = cv2.connectedComponentsWithStats(wm, 8)
        cands = []
        for j in range(1, nm):
            a = int(sm[j, cv2.CC_STAT_AREA])
            if a < 30 or a > 900:
                continue
            w = int(sm[j, cv2.CC_STAT_WIDTH]); hh = int(sm[j, cv2.CC_STAT_HEIGHT])
            if w > 55 or hh > 55:
                continue
            x, y = float(cm[j][0]), float(cm[j][1])
            # 隔离度：周围 61x61 白色占比
            x0, x1 = max(0, int(x) - 30), min(W, int(x) + 31)
            y0, y1 = max(0, int(y) - 30), min(H, int(y) + 31)
            wf = float(wm[y0:y1, x0:x1].mean())
            if wf > 0.22:
                continue
            # 排除人体框内
            inbox = any(bx0 <= x <= bx1 and by0 <= y <= by1 for (bx0, by0, bx1, by1) in people)
            # 必须在运动前景附近（球在飞/在滚）
            x0b, x1b = max(0, int(x) - 8), min(W, int(x) + 9)
            y0b, y1b = max(0, int(y) - 8), min(H, int(y) + 9)
            mov = float(fg[y0b:y1b, x0b:x1b].mean())
            score = (1.0 - wf) * min(1.0, a / 120.0)
            cands.append((x, y, a, wf, mov, inbox, score))
        # 关联
        used = set()
        for tr in tracks:
            if not tr['pts'] or i - tr['last'] > 3:
                continue
            lx, ly = tr['pts'][-1][1], tr['pts'][-1][2]
            px, py = lx + tr['vx'], ly + tr['vy']
            best, bd = None, 110.0
            for k, c in enumerate(cands):
                if k in used:
                    continue
                d = ((c[0] - px) ** 2 + (c[1] - py) ** 2) ** 0.5
                if d < bd:
                    best, bd = k, d
            if best is not None:
                c = cands[best]
                used.add(best)
                x, y = c[0], c[1]
                tr['vx'] = 0.5 * tr['vx'] + 0.5 * (x - lx)
                tr['vy'] = 0.5 * tr['vy'] + 0.5 * (y - ly)
                tr['pts'].append((t, x, y, c[2], c[3], c[4]))
                tr['last'] = i
        for k, c in enumerate(cands):
            if k not in used and not c[5]:
                tracks.append({'pts': [(t, c[0], c[1], c[2], c[3], c[4])],
                               'vx': 0.0, 'vy': 0.0, 'last': i})
        if t_land - 0.5 <= t <= t_land + 0.3:
            saved.append((bgr, cands, tracks))
    tracks = [tr for tr in tracks if len(tr['pts']) >= 4]
    # 评分：速度大 + 轨迹长
    def tscore(tr):
        pts = tr['pts']
        sp = [np.hypot(pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]) for k in range(1, len(pts))]
        return float(np.median(sp)) * len(pts) ** 0.5
    tracks.sort(key=lambda tr: -tscore(tr))
    print('  轨迹(>=4点) %d 条，前 8：' % len(tracks))
    for tr in tracks[:8]:
        pts = tr['pts']
        sp = np.array([np.hypot(pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]) for k in range(1, len(pts))])
        print('   n=%2d  %.2f→%.2f  (%4.0f,%4.0f)→(%4.0f,%4.0f)  vmed=%4.0f vmax=%4.0f  end=%+.2fs' %
              (len(pts), pts[0][0], pts[-1][0], pts[0][1], pts[0][2], pts[-1][1], pts[-1][2],
               np.median(sp), sp.max(), pts[-1][0] - t_land))
    # 保存落地前 0.5s 起每 0.1s 一张，画出最优轨迹
    os.makedirs(OUT, exist_ok=True)
    top = tracks[0]['pts'] if tracks else []
    for k, (bgr, cands, trs) in enumerate(saved):
        if k % 3:
            continue
        img = bgr.copy()
        for (x, y) in [(p[1], p[2]) for p in top]:
            cv2.circle(img, (int(x), int(y)), 10, (0, 0, 255), 2)
        for c in cands:
            cv2.circle(img, (int(c[0]), int(c[1])), 14, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(OUT, 't2_%.2f_%02d.png' % (t_land, k)), img)
    return tracks


if __name__ == '__main__':
    for a in (sys.argv[1:] or ['12.16']):
        probe(float(a))
