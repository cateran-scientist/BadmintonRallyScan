# -*- coding: utf-8 -*-
"""调用朋友的 badminton.audio_hits 得到「朋友识别的击球点」，按视频缓存到 sig/

* 朋友的源码默认在 `P:\\guoxi\\SynologyDrive\\Desktop\\Badminton-Windows-TwoPass-Source`
  （可用环境变量 FRIEND_SRC 覆盖）；找不到时退回到本文件内的同款实现。
* 结果缓存为 sig/friend_hits_<sha1>.json，第二次读只要几毫秒。
"""
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
FRIEND_SRC = os.environ.get('FRIEND_SRC') or \
    r'P:\guoxi\SynologyDrive\Desktop\Badminton-Windows-TwoPass-Source'
SENSITIVITY = 1.17          # 与 viz_friend.py 里一致
AUDIO_HZ, WINDOW, HOP = 16000, 384, 160


def cache_path(video):
    h = hashlib.sha1(os.path.normcase(os.path.abspath(video)).encode()).hexdigest()[:16]
    return os.path.join(ROOT, 'sig', 'friend_hits_%s.json' % h)


def _local_audio_hits(video, sensitivity):
    """朋友的 audio_hits 的同款实现（源码不可用时的退路）"""
    with tempfile.TemporaryFile() as pcm:
        subprocess.run([FFMPEG, '-hide_banner', '-nostdin', '-v', 'error', '-i', str(video),
                        '-map', '0:a:0?', '-vn', '-ac', '1',
                        '-af', 'aresample=16000:async=1:first_pts=0',
                        '-f', 's16le', 'pipe:1'], stdout=pcm, stderr=subprocess.PIPE, check=False)
        pcm.seek(0)
        bands, tail = [], b''
        window = np.hanning(WINDOW)
        freqs = np.fft.rfftfreq(WINDOW, 1 / AUDIO_HZ)
        masks = [(freqs >= lo) & (freqs < hi)
                 for lo, hi in ((900, 1900), (1900, 3200), (3200, 4700), (4700, 6800))]
        while True:
            block = pcm.read(2 * HOP * 1000)
            if not block:
                break
            samples = np.frombuffer(tail + block, dtype='<i2')
            if len(samples) < WINDOW:
                break
            frames = np.lib.stride_tricks.sliding_window_view(samples, WINDOW)[::HOP]
            power = abs(np.fft.rfft(frames * window, axis=1)) ** 2
            bands.append(10 * np.log10(1 + np.column_stack(
                [power[:, m].mean(axis=1) for m in masks])))
            tail = samples[len(frames) * HOP:].tobytes()
    if not bands:
        return np.empty((0, 2))
    levels = np.concatenate(bands)
    if len(levels) < 30:
        return np.empty((0, 2))
    previous = np.pad(levels, ((9, 0), (0, 0)), mode='edge')
    background = np.median(np.stack([previous[i:i + len(levels)] for i in range(7)]), axis=0)
    rise = np.sort(levels - background, axis=1)[:, 1]
    edges = np.arange(0, len(rise), 200)
    local = np.array([np.percentile(rise[max(i - 180, 0):i + 200], 90) for i in edges])
    threshold = np.maximum(7.0, 3.1 * np.interp(np.arange(len(rise)), edges, local))
    strength = rise / threshold
    candidates = np.flatnonzero((strength >= 1 / sensitivity) & (levels[:, 1] > 49))
    accepted = []
    for group in np.split(candidates, np.flatnonzero(np.diff(candidates) > 21) + 1):
        if len(group):
            peak = group[np.argmax(strength[group])]
            accepted.append(((peak * HOP + WINDOW / 2) / AUDIO_HZ, float(strength[peak])))
    return np.asarray(accepted).reshape(-1, 2)


def compute(video, sensitivity=SENSITIVITY):
    import sys
    hits = None
    if os.path.isdir(FRIEND_SRC):
        if FRIEND_SRC not in sys.path:
            sys.path.insert(0, FRIEND_SRC)
        try:
            import badminton as B
            hits = B.audio_hits(FFMPEG, Path(video), sensitivity)
            src = 'friend'
        except Exception:
            hits = None
    if hits is None:
        hits = _local_audio_hits(video, sensitivity)
        src = 'local'
    hits = np.asarray(hits, float).reshape(-1, 2)
    out = [[round(float(t), 2), round(float(s), 3)] for t, s in hits]
    json.dump(dict(video=os.path.abspath(video), sensitivity=sensitivity, src=src, hits=out),
              open(cache_path(video), 'w', encoding='utf-8'), ensure_ascii=False)
    return out


def get(video, use_cache=True):
    """返回 [[t, strength], ...]；有缓存直接读"""
    p = cache_path(video)
    if use_cache and os.path.exists(p):
        try:
            return json.load(open(p, encoding='utf-8'))['hits']
        except Exception:
            pass
    return compute(video)


if __name__ == '__main__':
    import sys
    import time
    v = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'annot.mp4')
    t0 = time.time()
    h = get(v, use_cache=False)
    print('击球 %d 个，用时 %.1fs' % (len(h), time.time() - t0))
