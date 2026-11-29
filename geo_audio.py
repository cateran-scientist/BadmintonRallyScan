# -*- coding: utf-8 -*-
"""音频冲击峰交叉校验：与运动量切分结果对比，并对每个回合数拍

仅做交叉验证用，不参与切分。
"""
import subprocess
import sys

import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'


def load_audio(video, start, dur, sr=16000):
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', str(start),
           '-t', str(dur), '-i', video, '-vn', '-ac', '1', '-ar', str(sr),
           '-f', 's16le', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
    raw = p.stdout.read()
    p.stdout.close()
    p.wait()
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def main():
    video = sys.argv[1]
    start = float(sys.argv[2])
    dur = float(sys.argv[3])
    sr = 16000
    y = load_audio(video, start, dur, sr)
    # 4-8 kHz 带通（击球声能量集中于此），10ms 帧
    hop = 160
    win = 512
    n = (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx] * np.hanning(win)[None, :]
    sp = np.abs(np.fft.rfft(fr, axis=1))
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    band = (freqs >= 3500) & (freqs <= 7500)
    env = sp[:, band].sum(axis=1)
    # 自适应门限：3 秒滑动中位数 * 系数，且有绝对下限
    k = 300
    med = np.array([np.median(env[max(0, i - k):i + k + 1]) for i in range(n)])
    floor = np.percentile(env, 20)
    thr = np.maximum(med * 6.0, floor * 3.0)
    hit = env > thr
    # 120ms 内只保留最强
    events = []
    i = 0
    minsep = int(0.12 * sr / hop)
    while i < n:
        if hit[i]:
            j = min(n, i + minsep)
            k2 = i + int(np.argmax(env[i:j]))
            events.append((k2 * hop / sr, env[k2]))
            i = j
        else:
            i += 1
    print('audio hits: %d in %.1fs  (%.1f/min)' % (len(events), dur, len(events) / dur * 60))
    ev = np.array([e[0] for e in events]) if events else np.array([])
    for s in range(0, int(dur), 5):
        t0, t1 = s, s + 5
        c = int(np.sum((ev >= t0) & (ev < t1)))
        print('%7.1f  %2d %s' % (start + t0, c, '#' * c))


if __name__ == '__main__':
    main()
