# -*- coding: utf-8 -*-
"""用朋友的 badminton.audio_hits 跑一遍，缓存成 sig/friend_hits_<hash>.json"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

SRC = r'P:\guoxi\SynologyDrive\Desktop\Badminton-Windows-TwoPass-Source'
FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
ROOT = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, SRC)
import badminton as B   # noqa: E402


def cache_path(video):
    h = hashlib.sha1(os.path.normcase(os.path.abspath(video)).encode()).hexdigest()[:16]
    return os.path.join(ROOT, 'sig', 'friend_hits_%s.json' % h)


def compute(video, sensitivity=1.17):
    t0 = time.time()
    hits = B.audio_hits(FFMPEG, Path(video), sensitivity)
    hits = np.asarray(hits, float).reshape(-1, 2)
    out = [[round(float(t), 2), round(float(s), 2)] for t, s in hits]
    json.dump(dict(video=os.path.abspath(video), sensitivity=sensitivity,
                   hits=out, seconds=round(time.time() - t0, 1)),
              open(cache_path(video), 'w', encoding='utf-8'), ensure_ascii=False)
    return out


if __name__ == '__main__':
    v = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'annot.mp4')
    t0 = time.time()
    out = compute(v)
    print('击球 %d 个，用时 %.1fs' % (len(out), time.time() - t0))
    print(out[:10])
