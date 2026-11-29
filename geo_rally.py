# -*- coding: utf-8 -*-
"""球场多边形内运动量 -> 回合切分（不依赖球检测）

用法见 __main__ 里的参数说明。
"""
import argparse
import os
import subprocess

import cv2
import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'


def parse_poly(s):
    pts = []
    for part in s.split(';'):
        part = part.strip()
        if not part:
            continue
        x, y = part.split(',')
        pts.append((float(x), float(y)))
    return np.array(pts, np.float32)


def decode(video, start, dur, fps, w, h, pix='gray'):
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error',
           '-ss', str(start), '-t', str(dur), '-i', video,
           '-vf', 'fps=%g,scale=%d:%d' % (fps, w, h),
           '-pix_fmt', pix, '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    ch = 1 if pix == 'gray' else 3
    fsz = w * h * ch
    while True:
        buf = p.stdout.read(fsz)
        if len(buf) < fsz:
            break
        a = np.frombuffer(buf, np.uint8)
        yield a.reshape(h, w) if ch == 1 else a.reshape(h, w, 3)
    p.stdout.close()
    p.wait()


def smooth(x, k):
    if k <= 1:
        return x
    ker = np.ones(k, np.float32) / k
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode='edge')
    return np.convolve(xp, ker, mode='valid')[:len(x)]


def segment(act, fps, hi, lo, hold, minlen, maxlen, gap):
    segs = []
    inside = False
    t0 = 0.0
    last = 0.0
    for i, v in enumerate(act):
        t = i / fps
        if not inside:
            if v >= hi:
                inside = True
                t0 = t
                last = t
        else:
            if v >= lo:
                last = t
            elif t - last >= hold:
                inside = False
                segs.append([t0, last])
    if inside:
        segs.append([t0, last])
    if not segs:
        return []
    # 合并近邻
    merged = [segs[0]]
    for s in segs[1:]:
        if s[0] - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], s[1])
        else:
            merged.append(s)
    out = []
    for s, e in merged:
        if e - s < minlen:
            continue
        if e - s > maxlen:
            out.append([s, s + maxlen, True])
            continue
        out.append([s, e, False])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--start', type=float, required=True)
    ap.add_argument('--dur', type=float, required=True)
    ap.add_argument('--poly', required=True, help='归一化 "x,y; x,y; ..."')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--w', type=int, default=640)
    ap.add_argument('--h', type=int, default=360)
    ap.add_argument('--thr', type=int, default=20, help='前景灰度差阈值')
    ap.add_argument('--mode', default='lag', choices=['lag', 'bg', 'flow'],
                    help='lag=短时帧差  bg=背景差分  flow=光流速度')
    ap.add_argument('--lag', type=float, default=0.4, help='短时帧差间隔(秒)')
    ap.add_argument('--spd', type=float, default=60.0, help='光流模式：速度阈值(px/s)')
    ap.add_argument('--minarea', type=int, default=25, help='连通域最小面积(px)')
    ap.add_argument('--hi', type=float, default=None, help='进入回合阈值(占多边形面积比)')
    ap.add_argument('--lo', type=float, default=None)
    ap.add_argument('--hold', type=float, default=0.5)
    ap.add_argument('--minlen', type=float, default=3.0)
    ap.add_argument('--maxlen', type=float, default=60.0)
    ap.add_argument('--gap', type=float, default=2.5)
    ap.add_argument('--bgstep', type=int, default=6)
    ap.add_argument('--montage', action='store_true')
    ap.add_argument('--overlay', action='store_true')
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    W, H = args.w, args.h
    poly = parse_poly(args.poly)
    px = np.round(poly * np.array([W, H])).astype(np.int32)
    pmask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(pmask, [px], 255)
    area = int((pmask > 0).sum())

    frames = np.stack([f for f in decode(args.video, args.start, args.dur,
                                         args.fps, W, H, 'gray')])
    N = frames.shape[0]
    print('decoded %d frames @ %g fps' % (N, args.fps))

    # 亮度归一化：按多边形内均值把每帧拉到同一亮度，抵消自动曝光/LED 闪烁
    wts = pmask.reshape(-1).astype(bool)
    means = np.array([float(f.reshape(-1)[wts].mean()) for f in frames], np.float32)
    ref = float(np.median(means))
    gain = (ref / np.maximum(means, 1.0)).astype(np.float32)
    print('brightness gain range %.3f..%.3f' % (gain.min(), gain.max()))
    bgsum = np.zeros((H, W), np.float32)
    for i in range(N):
        frames[i] = cv2.convertScaleAbs(frames[i], alpha=float(gain[i]))
        bgsum += frames[i]
    bg = np.clip(bgsum / N, 0, 255).astype(np.uint8)

    lag = max(1, int(round(args.lag * args.fps)))
    act = np.zeros(N, np.float32)
    cnt = np.zeros(N, np.int32)
    m0 = None
    kern = np.ones((3, 3), np.uint8)
    for i in range(N):
        if args.mode == 'flow':
            if i == 0:
                continue
            fl = cv2.calcOpticalFlowFarneback(frames[i - 1], frames[i], None,
                                              0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2) * args.fps
            m = ((mag > args.spd) & (pmask > 0)).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
            good = int(m.sum())
            cnt[i] = good
            act[i] = good / float(area)
            if m0 is None:
                m0 = m
            continue
        if args.mode == 'lag':
            j = i - lag
            if j < 0:
                continue
            d = cv2.absdiff(frames[i], frames[j])
        else:
            d = cv2.absdiff(frames[i], bg)
        m = ((d > args.thr) & (pmask > 0)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kern)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        good = 0
        if n > 1:
            ar = st[1:, cv2.CC_STAT_AREA]
            good = int(ar[ar >= args.minarea].sum())
        cnt[i] = good
        act[i] = good / float(area)
        if i == lag:
            m0 = m

    qs = [1, 5, 10, 25, 50, 75, 85, 90, 95, 99]
    print('activity percentiles: ' + '  '.join(
        'p%d=%.4f' % (q, np.percentile(act, q)) for q in qs))
    print('area px=%d  mean=%.4f  max=%.4f' % (area, act.mean(), act.max()))

    s = smooth(act, max(1, int(round(0.5 * args.fps))))
    hi = args.hi if args.hi is not None else float(np.percentile(s, 85))
    lo = args.lo if args.lo is not None else 0.40 * hi
    print('threshold hi=%.4f lo=%.4f' % (hi, lo))
    segs = segment(s, args.fps, hi, lo, args.hold, args.minlen, args.maxlen, args.gap)
    print('rallies=%d' % len(segs))

    with open(os.path.join(args.outdir, 'activity.csv'), 'w', encoding='utf-8') as f:
        f.write('t_rel,t_abs,act,cnt\n')
        for i in range(N):
            f.write('%.2f,%.2f,%.5f,%d\n' % (i / args.fps, args.start + i / args.fps,
                                             act[i], cnt[i]))
    with open(os.path.join(args.outdir, 'rallies.csv'), 'w', encoding='utf-8') as f:
        f.write('idx,t_start_abs,t_end_abs,dur,mean_act,capped\n')
        for k, (a, b, cap) in enumerate(segs):
            ia, ib = int(a * args.fps), int(b * args.fps)
            ma = float(act[ia:max(ib, ia + 1)].mean())
            f.write('%d,%.2f,%.2f,%.2f,%.4f,%d\n' % (k + 1, args.start + a,
                                                     args.start + b, b - a, ma, int(cap)))
            print('  #%02d  %8.2f -> %8.2f  dur=%5.2f  mean=%.4f%s'
                  % (k + 1, args.start + a, args.start + b, b - a, ma,
                     ' (capped)' if cap else ''))

    # 调试图：背景 + 多边形 + 首帧前景
    dbg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
    cv2.polylines(dbg, [px], True, (0, 0, 255), 2)
    fm = cv2.cvtColor((m0 * 255), cv2.COLOR_GRAY2BGR)
    cv2.polylines(fm, [px], True, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(args.outdir, 'debug_bg_poly.jpg'), dbg)
    cv2.imwrite(os.path.join(args.outdir, 'debug_fg.jpg'), fm)

    # 叠加视频：给人工核对用
    if args.overlay:
        vw = cv2.VideoWriter(os.path.join(args.outdir, 'overlay.mp4'),
                             cv2.VideoWriter_fourcc(*'mp4v'),
                             args.fps, (W, H), True)
        for i in range(N):
            im = cv2.cvtColor(frames[i], cv2.COLOR_GRAY2BGR)
            cv2.polylines(im, [px], True, (0, 0, 255), 1)
            hh = int(80 * min(1.0, act[i] / 0.15))
            cv2.rectangle(im, (6, H - 6), (14, H - 6 - hh), (0, 255, 0), -1)
            if any(a * args.fps <= i <= b * args.fps for a, b, _ in segs):
                cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 0, 255), 5)
            cv2.putText(im, '%.2f' % (args.start + i / args.fps), (W - 100, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            vw.write(im)
        vw.release()
        print('overlay written')

    # 边界帧拼图（彩色二次解码）
    if args.montage and segs:
        need = []
        for a, b, _ in segs:
            need += [max(0.0, a - 0.6), a, b, min(args.dur, b + 0.6)]
        idx = sorted(set(int(round(x * args.fps)) for x in need))
        keep = {}
        for i, fr in enumerate(decode(args.video, args.start, args.dur,
                                      args.fps, W, H, 'bgr24')):
            if i in idx:
                keep[i] = fr.copy()
                if len(keep) == len(idx):
                    break
        for k, (a, b, _) in enumerate(segs):
            ts = [max(0.0, a - 0.6), a, b, min(args.dur, b + 0.6)]
            tiles = []
            for t in ts:
                i = int(round(t * args.fps))
                fr = keep.get(i)
                if fr is None:
                    fr = np.zeros((H, W, 3), np.uint8)
                fr = fr.copy()
                cv2.putText(fr, '%.1f' % t, (6, H - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 255), 2)
                tiles.append(fr)
            mt = np.hstack(tiles)
            cv2.putText(mt, 'rally %02d  %0.1f-%0.1f' % (k + 1, a, b),
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imwrite(os.path.join(args.outdir, 'edge_%02d.jpg' % (k + 1)), mt)
        print('montage written: %d' % len(segs))


if __name__ == '__main__':
    main()
