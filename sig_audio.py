# -*- coding: utf-8 -*-
"""从视频音轨提取击球声指标（100 Hz）

与朋友 badminton.py 的 audio_hits 同一套特征：4 个频段能量、相对局部底噪的抬升、
自适应门限，输出连续 strength 曲线和击球点列表。
"""
import os
import subprocess
import sys

import numpy as np

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
AUDIO_HZ, WINDOW, HOP = 16000, 384, 160
FPS_A = AUDIO_HZ / HOP  # 100 Hz


def decode_pcm(video):
    r = subprocess.run(
        [FFMPEG, '-hide_banner', '-nostdin', '-v', 'error', '-i', video,
         '-map', '0:a:0', '-vn', '-ac', '1',
         '-af', 'aresample=16000:async=1:first_pts=0', '-f', 's16le', 'pipe:1'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        raise RuntimeError('音轨解码失败: ' + r.stderr.decode('utf-8', 'replace'))
    return np.frombuffer(r.stdout, dtype='<i2').astype(np.float32)


def band_levels(samples):
    window = np.hanning(WINDOW).astype(np.float32)
    freqs = np.fft.rfftfreq(WINDOW, 1 / AUDIO_HZ)
    masks = [(freqs >= lo) & (freqs < hi)
             for lo, hi in ((900, 1900), (1900, 3200), (3200, 4700), (4700, 6800))]
    n_frames = 1 + (len(samples) - WINDOW) // HOP
    out = np.empty((n_frames, 4), np.float32)
    step = 4000
    for s in range(0, n_frames, step):
        e = min(n_frames, s + step)
        idx = s * HOP + np.arange((e - s))[:, None] * HOP + np.arange(WINDOW)[None, :]
        frames = samples[idx] * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        out[s:e] = 10 * np.log10(1 + np.column_stack(
            [power[:, m].mean(axis=1) for m in masks]))
    return out


def hits_from_levels(levels):
    prev = np.pad(levels, ((9, 0), (0, 0)), mode='edge')
    background = np.median(np.stack([prev[i:i + len(levels)] for i in range(7)]), axis=0)
    rise = np.sort(levels - background, axis=1)[:, 1]
    edges = np.arange(0, len(rise), 200)
    local = np.array([np.percentile(rise[max(i - 180, 0):i + 200], 90) for i in edges])
    thr = np.maximum(7.0, 3.1 * np.interp(np.arange(len(rise)), edges, local))
    strength = rise / thr
    return rise, strength, local


def main():
    video = sys.argv[1] if len(sys.argv) > 1 else r'P:\tracknet\annot.mp4'
    out = sys.argv[2] if len(sys.argv) > 2 else r'P:\tracknet\sig\audio.csv'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    samples = decode_pcm(video)
    print('pcm %.1fs' % (len(samples) / AUDIO_HZ))
    levels = band_levels(samples)
    raise_, strength, local = hits_from_levels(levels)
    t = (np.arange(len(levels)) * HOP + WINDOW / 2) / AUDIO_HZ
    np.save(out.replace('.csv', '_levels.npy'), levels)
    with open(out, 'w', encoding='utf-8') as f:
        f.write('t,b1,b2,b3,b4,rise,strength,local\n')
        for i in range(len(t)):
            f.write('%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.2f\n' % (
                t[i], levels[i, 0], levels[i, 1], levels[i, 2], levels[i, 3],
                raise_[i], strength[i], local[i] if i < len(local) else local[-1]))
    print('wrote', out, len(t), 'frames')
    # 简便起见：strength>=1 的局部极大值作为击球候选
    cand = np.flatnonzero(strength >= 1.0)
    peaks = []
    for g in np.split(cand, np.flatnonzero(np.diff(cand) > 21) + 1):
        if len(g):
            p = g[np.argmax(strength[g])]
            peaks.append((t[p], strength[p]))
    with open(out.replace('.csv', '_hits.csv'), 'w', encoding='utf-8') as f:
        f.write('t,strength\n')
        for tt, ss in peaks:
            f.write('%.3f,%.3f\n' % (tt, ss))
    print('hit candidates:', len(peaks))


if __name__ == '__main__':
    main()
