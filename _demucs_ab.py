# -*- coding: utf-8 -*-
"""离线 A/B：对比「原始音频」与「Demucs 去人声音频」上的机标击球检测。

完全复用线上 rally_stream 的音频判据（audio48 + drop_shoe_hits），
不改 app_server / rally_stream 的任何逻辑。
"""
import json
import subprocess
import sys

import numpy as np

import audio48
import rally_stream as RS

FFMPEG = audio48.FFMPEG
SR = 48000


def load_audio(path, t0=0.0, t1=None):
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % t0]
    if t1 is not None:
        cmd += ['-to', '%.3f' % t1]
    cmd += ['-i', path, '-map', '0:a:0?', '-vn', '-ac', '1', '-ar', str(SR),
            '-f', 'f32le', '-']
    raw = subprocess.run(cmd, capture_output=True).stdout
    return np.frombuffer(raw, dtype='<f4').astype(np.float32)


def candidates_all(x, step=4.0, pad=1.0):
    """按线上 4 秒一片 + 前后 1 秒上下文，收集全部候选。"""
    ev = []
    n = len(x) / SR
    t = 0.0
    while t < n - 1e-6:
        a, b = t, min(t + step, n)
        w0, w1 = max(0.0, a - pad), min(n, b + pad)
        i0, i1 = int(round(w0 * SR)), int(round(w1 * SR))
        if i1 - i0 < audio48.NFFT:
            break
        seg = x[i0:i1]
        t_rel, E, FLAT, FLAT2 = audio48.band_env(seg)
        for e in audio48.candidates(None, t_rel, E, FLAT, FLAT2):
            tt = e['t'] + w0
            if a - 1e-6 <= tt < b - 1e-6:
                e['cover2'] = audio48.excess_cover(seg, e['t'])
                e['harm'] = audio48.harmonicity(seg, e['t'])
                e['t'] = float(tt)
                ev.append(e)
        t += step
    return ev


def detect(x):
    ev = candidates_all(x)
    times = np.array([e['t'] for e in ev], float)
    hfs = np.array([e['hf'] for e in ev], float)
    floor = RS.DetectJob._hf_floor(times, hfs)
    hs = audio48.detect_hits(ev, 'balanced', hf_floor=floor)
    kept = RS.drop_shoe_hits(hs, ev, times)
    return ev, kept


def load_labels():
    d = json.load(open(r'P:\tracknet\app_state.json', encoding='utf-8'))
    k = [x for x in d if x.lower().endswith('annot.mp4')][0]
    v = d[k]

    def tv(z):
        return z['t'] if isinstance(z, dict) else (z if isinstance(z, (int, float)) else z[0])

    return np.array(sorted(tv(z) for z in v['hits_audible']), float)


def evaluate(name, hits, H, t1, tol=0.35):
    A = np.array(sorted(h['t'] for h in hits if h['t'] <= t1), float)
    H = H[H <= t1]
    if len(A):
        det = np.array([np.min(np.abs(A - h)) <= tol for h in H])
        dmin = np.array([np.min(np.abs(H - a)) for a in A])
        matched = dmin <= tol
    else:
        det = np.zeros(len(H), bool)
        matched = np.zeros(0, bool)
    rec = det.mean() if len(H) else 0.0
    prec = matched.mean() if len(A) else 0.0
    print('[%s] 机标 %d 拍 / 人标可闻 %d 拍' % (name, len(A), len(H)))
    print('  检测率 %.1f%% (%d/%d)  可信度 %.1f%% (%d/%d)  误报 %d'
          % (100 * rec, int(det.sum()), len(H), 100 * prec, int(matched.sum()),
             len(A), int((~matched).sum())))
    miss = H[~det]
    fp = A[~matched] if len(A) else np.zeros(0)
    if len(miss):
        print('  漏检:', ', '.join('%.2f' % t for t in miss))
    if len(fp):
        print('  误报:', ', '.join('%.2f' % t for t in fp))
    return rec, prec, A


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else r'P:\tracknet\annot.mp4'
    t0 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    t1 = float(sys.argv[3]) if len(sys.argv) > 3 else 175.0
    H = load_labels()
    x = load_audio(src, t0, t1)
    print('音频 %.1fs' % (len(x) / SR))
    ev, kept = detect(x)
    evaluate(src, kept, H, t1)


if __name__ == '__main__':
    main()
