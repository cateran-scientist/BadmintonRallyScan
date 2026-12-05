# -*- coding: utf-8 -*-
"""击球画面（画面侧的击球指标）离线分析。

做什么
------
固定机位下，击球瞬间画面里最突出的物理线索是「球拍/手臂的快速挥动」：
帧间光流的最大速度会突然抬升到平日的 3~5 倍。本脚本逐帧算这个量，
平滑后归一化成 0~1 的「击球画面分数」，并给出峰点（候选击球画面）。

另外按你的观察，发球还有一个独立特征：全场安静几秒 → 突然有人动。
脚本顺带记录每个峰点前面 3.5~0.6 秒的安静程度，用来标记「像发球」的峰。

口径（与 _vh* 实验脚本一致）
--------------------------
- 解码 30fps / 640x360 灰度；
- 光流 Farneback 在半分辨率 320x180 上算（分辨率再低挥拍尖峰会被磨平，
  再高 Farneback 慢 12 倍且噪声更大）；
- 取「远区」（y 0.38~0.58，远端两名球员的上半身）内光流模长的最大值，平滑 0.25s；
- 分数 = 按本视频自己的 p50 / p99.5 线性归一化，峰点阈值取分数的 p90。

用法
----
    venv\\Scripts\\python.exe scene_hit.py [视频] [--t0 0] [--t1 0] [--fps 30] [--eval]

不传视频时默认 annot.mp4；--t1 0 表示到片尾；--eval 会拿 app_state.json 里的人标
击球做一次检测率/可信度体检（只在有标注的片段上有意义）。

产出
----
    sig/vhit_<sha1(视频绝对路径)[:16]>.json
    结构：{schema, path, fps, t0, t1, score:[[t,v]...], events:[[t,v,serve]...],
           stats:{...}, saved}
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SIG_DIR = os.path.join(ROOT, 'sig')
DEFAULT_VIDEO = os.path.join(ROOT, 'annot.mp4')
FFMPEG_CANDIDATES = [
    os.environ.get('FFMPEG', ''),
    r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe',
    'ffmpeg',
]
W, H = 640, 360
FLOW_W, FLOW_H = 320, 180
LAG, THR = 2, 18          # 帧差：隔 2 帧、灰度差 >18 算运动
SMOOTH_S = 0.25           # 平滑窗（挥拍持续约 0.3s）
PEAK_GAP = 0.45           # 两个峰最小间隔（人标最短间隔 0.54s）
SCHEMA = 1


def find_ffmpeg():
    for p in FFMPEG_CANDIDATES:
        if p and (os.path.isfile(p) or p == 'ffmpeg'):
            return p
    raise SystemExit('找不到 ffmpeg：请设置环境变量 FFMPEG 或把 ffmpeg 放进 PATH')


def key_of(path):
    return os.path.normcase(os.path.abspath(path))


def signal_file(path):
    key = hashlib.sha1(key_of(path).encode()).hexdigest()[:16]
    return os.path.join(SIG_DIR, 'vhit_%s.json' % key)


def smooth(x, win):
    win = max(1, int(win))
    return np.convolve(x, np.ones(win) / win, mode='same')


def build_masks():
    yy, xx = np.mgrid[0:H, 0:W]
    Y, X = yy / H, xx / W
    court = (Y > 0.10) & (Y < 0.995) & (X > 0.02) & (X < 0.98)
    mid = court & (Y > 0.40) & (Y < 0.86)
    small = {}
    for name, m in (('far', court & (Y > 0.38) & (Y < 0.58)),
                    ('mid', mid)):
        small[name] = cv2.resize(m.astype(np.uint8), (FLOW_W, FLOW_H),
                                 interpolation=cv2.INTER_NEAREST) > 0
    return mid, small


def analyze(video, t0=0.0, t1=0.0, fps=30.0):
    ffmpeg = find_ffmpeg()
    mid_mask, flow_masks = build_masks()
    mid_area = float(mid_mask.sum())

    dur = ['-t', '%.3f' % (t1 - t0)] if t1 > t0 else []
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % t0] + dur + [
        '-i', video, '-vf', 'fps=%g,scale=%d:%d' % (fps, W, H), '-pix_fmt', 'gray',
        '-f', 'rawvideo', '-']
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 9)
    fsz = W * H
    flow = [0.0]
    mmid = [0.0]
    buf = []
    means = []
    prev_small = None
    n = 0
    t_start = time.time()
    while True:
        raw = p.stdout.read(fsz)
        if len(raw) < fsz:
            break
        fr = np.frombuffer(raw, np.uint8).reshape(H, W).copy()
        mi = float(fr.mean())
        means.append(mi)
        if len(means) > 300:
            means.pop(0)
        buf.append((fr, mi))
        if len(buf) > LAG:
            old, om = buf.pop(0)
            med = float(np.median(means))
            cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
            oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
            d = cv2.absdiff(cur, oldc)
            m = (d > THR).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            mmid.append(float((m > 0)[mid_mask].mean()))

        small = cv2.resize(fr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        if prev_small is None:
            flow.append(0.0)
        else:
            fl = cv2.calcOpticalFlowFarneback(prev_small, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
            flow.append(float(mag[flow_masks['far']].max()))
        prev_small = small
        n += 1
        if n % 1200 == 0:
            print('  已处理 %d 帧（%.1f 秒画面，用时 %.0fs）' %
                  (n, n / fps, time.time() - t_start), flush=True)
    p.stdout.close()
    p.wait()

    n = min(len(flow), len(mmid))
    flow = np.array(flow[:n], np.float32)
    mmid = np.array(mmid[:n], np.float32)
    flow_s = smooth(flow, SMOOTH_S * fps)
    mmid_s = smooth(mmid, 0.30 * fps)

    lo = float(np.percentile(flow_s, 50))
    hi = float(np.percentile(flow_s, 99.5))
    score = np.clip((flow_s - lo) / max(1e-6, hi - lo), 0, 1)
    thr = float(np.percentile(score, 90))

    # 峰点
    idx = np.where(score >= thr)[0]
    peaks = []
    for i in idx:
        if not peaks or (i - peaks[-1]) / fps >= PEAK_GAP:
            peaks.append(int(i))
        elif score[i] > score[peaks[-1]]:
            peaks[-1] = int(i)

    # 发球：峰前 3.5~0.6s 中带几乎不动，峰后 0.6s 明显动起来
    events = []
    for i in peaks:
        a = max(0, i - int(3.5 * fps))
        b = max(0, i - int(0.6 * fps))
        quiet = float(mmid_s[a:b].mean()) if b > a else float(mmid_s[i])
        after = float(mmid_s[i:min(n, i + int(0.6 * fps))].mean())
        is_serve = int(quiet < 0.012 and after > max(0.012, quiet * 1.8))
        events.append([round(t0 + i / fps, 2), round(float(score[i]), 3), is_serve])

    step = max(1, int(round(fps / 15.0)))
    pts = [[round(t0 + i / fps, 3), round(float(score[i]), 4)]
           for i in range(0, n, step)]
    stats = {'n_events': len(events), 'n_serve': sum(e[2] for e in events),
             'thr': round(thr, 4), 'lo': round(lo, 4), 'hi': round(hi, 4),
             'frames': int(n), 'elapsed': round(time.time() - t_start, 1)}
    return {'schema': SCHEMA, 'path': os.path.abspath(video), 'fps': fps,
            't0': round(t0, 2), 't1': round(t0 + n / fps, 2),
            'score': pts, 'events': events, 'stats': stats,
            'saved': time.strftime('%Y-%m-%d %H:%M:%S')}


def evaluate(res):
    try:
        st = json.load(open(os.path.join(ROOT, 'app_state.json'), encoding='utf-8'))
        key = key_of(res['path'])
        if key not in st:
            key = next((k for k in st if k.lower().endswith(os.path.basename(res['path']).lower())), None)
        if not key:
            print('（app_state.json 里没有这个视频的人标，跳过体检）')
            return
        hits = sorted(float(h) for h in st[key].get('hits') or [])
        if not hits:
            print('（这个人标视频没有 hits 标注，跳过体检）')
            return
        t1 = res['t1']
        hits = [h for h in hits if res['t0'] - 0.5 <= h <= t1 + 0.5]
        pe = np.array([e[0] for e in res['events']]) if res['events'] else np.array([])
        used, det = set(), 0
        for h in hits:
            if not len(pe):
                break
            j = int(np.argmin(np.abs(pe - h)))
            if abs(pe[j] - h) <= 0.5 and j not in used:
                used.add(j)
                det += 1
        fp = len(pe) - len(used)
        print('\n体检（人标 %d 拍，±0.5s）：检出 %d（%.0f%%） 候选 %d 点 误 %d 可信度 %.0f%%'
              % (len(hits), det, 100.0 * det / max(1, len(hits)), len(pe), fp,
                 100.0 * det / max(1, len(pe))))
    except Exception as e:
        print('体检失败：%r' % (e,))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video', nargs='?', default=DEFAULT_VIDEO)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=0.0)
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--eval', action='store_true')
    a = ap.parse_args()
    if not os.path.isfile(a.video):
        raise SystemExit('视频不存在：%s' % a.video)
    print('分析 %s  [%.1f, %s] @%gfps' %
          (a.video, a.t0, ('%.1f' % a.t1) if a.t1 > a.t0 else '片尾', a.fps))
    res = analyze(a.video, a.t0, a.t1, a.fps)
    os.makedirs(SIG_DIR, exist_ok=True)
    out = signal_file(a.video)
    tmp = out + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False)
    os.replace(tmp, out)
    print('已写入 %s' % out)
    print('  %s' % res['stats'])
    if a.eval:
        evaluate(res)
    return 0


if __name__ == '__main__':
    sys.exit(main())
