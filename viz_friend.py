# -*- coding: utf-8 -*-
"""给朋友的 badminton.py 结果加可视化标记（不修改其源码）

复用 badminton.py 的 motion_signal / audio_hits，读取其 rallies.csv，
渲染：ROI 框 + 回合区间高亮 + 运动量曲线 + 击球声刻度。
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
SRC = r'P:\guoxi\SynologyDrive\Desktop\Badminton-Windows-TwoPass-Source'
sys.path.insert(0, SRC)
import badminton as B  # noqa: E402


def read_rallies(csv_path):
    rows = []
    with open(csv_path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            rows.append((int(r['回合']), float(r['开始秒']), float(r['结束秒']),
                         r['判断依据'], r['精彩评分']))
    return rows


def motion_signal_fast(exe, video, roi):
    """与 badminton.motion_signal 完全等价，只去掉 -threads 1（像素结果不变）"""
    x0, y0, x1, y1 = roi
    left, right = round(x0 * B.WIDTH), round(x1 * B.WIDTH)
    top, bottom = round(y0 * B.HEIGHT), round(y1 * B.HEIGHT)
    filters = 'fps=%d,scale=%d:%d:flags=area,format=gray' % (
        B.VIDEO_HZ, B.WIDTH, B.HEIGHT)
    cmd = [exe, '-hide_banner', '-nostdin', '-v', 'error', '-i', str(video),
           '-map', '0:v:0', '-vf', filters, '-an', '-f', 'rawvideo', 'pipe:1']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    values, previous = [], None
    while True:
        raw = p.stdout.read(B.WIDTH * B.HEIGHT)
        if len(raw) != B.WIDTH * B.HEIGHT:
            break
        frame = np.frombuffer(raw, np.uint8).reshape(B.HEIGHT, B.WIDTH)
        crop = frame[top:bottom, left:right].astype(np.int16)
        if previous is None:
            values.append(0.0)
        else:
            delta = crop - previous
            delta -= int(np.median(delta))
            change = np.abs(delta)
            coverage = np.mean(change > 12)
            values.append(float(np.mean(np.clip(change - 8, 0, 42)))
                          if coverage < 0.35 else 0.0)
        previous = crop
    p.stdout.close()
    p.wait()
    return np.asarray(values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--csv', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--roi', default='0,0.43,1,1')
    args = ap.parse_args()

    sys.path.insert(0, SRC)
    roi = tuple(float(v) for v in args.roi.split(','))
    rallies = read_rallies(args.csv)
    print('rallies', len(rallies))

    motion = motion_signal_fast(FFMPEG, Path(args.video), roi)
    hits = B.audio_hits(FFMPEG, Path(args.video), 1.17)
    print('motion', len(motion), 'hits', len(hits))

    W, H = 640, 360
    hz = B.VIDEO_HZ
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out / 'overlay_friend.mp4'),
                         cv2.VideoWriter_fourcc(*'mp4v'), hz, (W, H), True)

    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-i', args.video,
           '-vf', 'fps=%d,scale=%d:%d' % (hz, W, H), '-pix_fmt', 'gray',
           '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    fsz = W * H
    x0, y0, x1, y1 = roi
    hi = float(np.percentile(motion, 95)) or 1.0
    i = 0
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        im = cv2.cvtColor(np.frombuffer(raw, np.uint8).reshape(H, W), cv2.COLOR_GRAY2BGR)
        t = i / hz
        cv2.rectangle(im, (int(x0 * W), int(y0 * H)), (int(x1 * W) - 1, int(y1 * H) - 1),
                      (0, 160, 255), 1)
        cur = None
        for num, a, b, ev, sc in rallies:
            if a <= t <= b:
                cur = (num, a, b, ev, sc)
                cv2.rectangle(im, (0, 0), (W - 1, H - 1), (0, 0, 255), 5)
                break
        # 运动量曲线（最近 40 秒滚动）
        band_top, band_h = H - 76, 70
        cv2.rectangle(im, (0, band_top), (W, H), (0, 0, 0), -1)
        span = int(40 * hz)
        start = max(0, i - span)
        seg = motion[start:i + 1]
        for k, v in enumerate(seg):
            h = int(min(1.0, v / hi) * band_h)
            if h > 0:
                cv2.line(im, (k * W // span, H - 2), (k * W // span, H - 2 - h), (0, 255, 0), 1)
        # 音频刻度
        for htime, _ in hits:
            if t - 40 <= htime <= t:
                xx = int((htime - (t - 40)) / 40 * W)
                cv2.line(im, (xx, band_top + 6), (xx, band_top + 18), (0, 220, 255), 1)
        # 回合区间在曲线上的投影
        for num, a, b, ev, sc in rallies:
            if b >= t - 40 and a <= t:
                xa = int(max(0, (a - (t - 40))) / 40 * W)
                xb = int(min(40, (b - (t - 40))) / 40 * W)
                cv2.line(im, (xa, band_top + 2), (xb, band_top + 2), (0, 0, 255), 2)
        label = 't=%7.2f' % t
        if cur:
            label += '  RALLY %02d  %s-%s  %s  score=%s' % (
                cur[0], ('%.1f' % cur[1]), ('%.1f' % cur[2]), cur[3], cur[4])
        else:
            label += '  idle'
        cv2.putText(im, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 255) if cur else (230, 230, 230), 2)
        vw.write(im)
        i += 1
    p.stdout.close()
    p.wait()
    vw.release()
    print('wrote', out / 'overlay_friend.mp4', 'frames', i)


if __name__ == '__main__':
    main()
