# -*- coding: utf-8 -*-
"""朋友的 Badminton-Windows-TwoPass 切回合算法接入。

两种模式（与朋友 GUI 一致）：
  classic —— badminton.py 的 detect_rallies：10fps 画面运动量 + 击球声起跳
  two     —— 再跑两轮精修：TrackNetV3 追球路 + MoveNet 姿态识别发球/落地

结果按「视频 + 模式」缓存到 sig/friend_rally_<sha1>_<mode>.json，
第二次打开只要几毫秒；视频文件改动（大小/mtime 变了）会自动重算。
计算放在后台线程，HTTP 只轮询状态，不阻塞页面。
"""
import hashlib
import json
import os
import shutil
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))

from friend_hits import FFMPEG, FRIEND_SRC, project_dir_of, video_fp8

ROI = (0.0, 0.43, 1.0, 1.0)     # 朋友算法默认的球场区域（画面下方 57%）
SENSITIVITY = 1.17              # 朋友 audio_hits 的默认灵敏度
CLASSIC_PARAMS = dict(gap=2.45, minimum=1.1, padding=0.65)
PADDING = 0.65

MODES = {'classic': '经典声画', 'two': '两轮精修'}
EVIDENCE_CN = {
    'audio+motion': '击球声与运动',
    'motion': '主要根据运动',
    'serve+landing': '发球姿态与落地球路',
    'serve+estimate': '发球姿态与球路（终点估算）',
}

_LOCK = threading.Lock()
_JOBS = {}      # (视频绝对路径, 模式) -> 状态字典


def _ffmpeg():
    if FFMPEG and os.path.isfile(FFMPEG):
        return FFMPEG
    exe = shutil.which('ffmpeg')
    if not exe:
        raise RuntimeError('找不到 ffmpeg，无法运行朋友的切回合算法')
    return exe


def _badminton():
    """导入朋友的 badminton 模块（优先用 FRIEND_SRC 里的源码）。"""
    if os.path.isdir(FRIEND_SRC) and FRIEND_SRC not in sys.path:
        sys.path.insert(0, FRIEND_SRC)
    try:
        import badminton
        return badminton
    except Exception as e:
        raise RuntimeError('无法导入朋友的 badminton.py：%s' % e)


def _key(video):
    return os.path.normcase(os.path.abspath(video))


def _hash(video):
    return hashlib.sha1(_key(video).encode()).hexdigest()[:16]


def cache_path(video, mode):
    return os.path.join(project_dir_of(video), 'sig',
                        'friend_rally_v%s_%s.json' % (video_fp8(video), mode))


def _file_sig(video):
    try:
        st = os.stat(video)
        return [int(st.st_mtime), int(st.st_size)]
    except OSError:
        return []


def _rallies_to_dicts(rallies):
    out = []
    for r in rallies:
        start = float(getattr(r, 'start', 0.0))
        end = float(getattr(r, 'end', 0.0))
        if not (end > start):
            continue
        out.append({
            'start': round(start, 3),
            'end': round(end, 3),
            'duration': round(end - start, 3),
            'hits': int(getattr(r, 'hits', 0) or 0),
            'intensity': round(float(getattr(r, 'intensity', 0.0) or 0.0), 3),
            'score': round(float(getattr(r, 'score', 0.0) or 0.0), 1),
            'evidence': str(getattr(r, 'evidence', '') or ''),
            'evidence_cn': EVIDENCE_CN.get(str(getattr(r, 'evidence', '') or ''), ''),
        })
    out.sort(key=lambda x: x['start'])
    return out


def _save(video, mode, rallies, elapsed, src):
    os.makedirs(os.path.join(project_dir_of(video), 'sig'), exist_ok=True)
    data = {
        'video': os.path.abspath(video),
        'mode': mode,
        'label': MODES.get(mode, mode),
        'src': src,
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'elapsed': round(float(elapsed), 1),
        'sig': _file_sig(video),
        'roi': list(ROI),
        'rallies': rallies,
    }
    f = cache_path(video, mode)
    tmp = f + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, f)


def _load(video, mode):
    """读缓存；视频文件变了就当作没有缓存。"""
    f = cache_path(video, mode)
    if not os.path.exists(f):
        return None
    try:
        with open(f, encoding='utf-8') as fh:
            j = json.load(fh)
    except Exception:
        return None
    if j.get('sig') and j['sig'] != _file_sig(video):
        return None
    j['cached'] = True
    return j


def _signals(video, notify):
    """画面运动量 + 击球声 + 经典回合（两轮精修也要用它们做粗筛）。"""
    B = _badminton()
    exe = _ffmpeg()
    notify('读取视频信息…')
    duration, has_audio = B.media_info(exe, video)
    notify('分析画面运动…')
    motion = B.motion_signal(exe, video, ROI)
    hits = np.empty((0, 2))
    if has_audio:
        notify('检测击球声…')
        hits = B.audio_hits(exe, video, SENSITIVITY)
    notify('切分经典回合…')
    duration = duration or len(motion) / B.VIDEO_HZ
    rallies = B.detect_rallies(motion, hits, duration,
                               CLASSIC_PARAMS['gap'], CLASSIC_PARAMS['minimum'],
                               CLASSIC_PARAMS['padding'])
    return exe, duration, motion, hits, rallies


def compute(video, mode, progress=None):
    """同步计算，返回 (rallies, elapsed, src)。只在后台线程里调用。"""
    def notify(msg, *_a):
        if progress:
            try:
                progress(msg)
            except Exception:
                pass

    t0 = time.time()
    exe, duration, motion, hits, classic = _signals(video, notify)
    if mode == 'classic':
        src = 'friend-classic'
        rallies = classic
        # 顺便把经典结果也缓存下来：以后切到「经典声画」不用再算 40 秒
        try:
            _save(video, 'classic', _rallies_to_dicts(rallies),
                  time.time() - t0, 'friend-classic')
        except Exception:
            pass
    else:
        notify('两轮精修：跟踪球路 + 识别发球姿态（CPU 会慢一些）…')
        from serve_detection import detect_served_rallies
        rallies = detect_served_rallies(
            exe, video, duration, motion, hits[:, 0], ROI, classic, PADDING,
            lambda msg, *_a: notify(msg), two_pass=True)
        src = 'friend-two'
    return _rallies_to_dicts(rallies), time.time() - t0, src


def _snapshot(job):
    return {
        'running': bool(job.get('running')),
        'message': job.get('message') or '',
        'error': job.get('error') or '',
        'elapsed': round(float(job.get('elapsed') or 0), 1),
        'rallies': job.get('rallies') or [],
        'cached': bool(job.get('cached')),
    }


def status(video, mode, refresh=False, autostart=True):
    """查询状态；没有缓存且 autostart 时自动起一个后台作业。"""
    if mode not in MODES:
        mode = 'classic'
    key = (_key(video), mode)
    if refresh:
        try:
            os.remove(cache_path(video, mode))
        except OSError:
            pass
        with _LOCK:
            old = _JOBS.get(key)
            # 上一次已结束（成功/失败）才允许重算；正在跑的不重复起作业
            if old and not old.get('running'):
                _JOBS.pop(key, None)
    with _LOCK:
        job = _JOBS.get(key)
        if job:
            snap = _snapshot(job)
            snap['mode'] = mode
            snap['label'] = MODES[mode]
            return snap
        cached = None if refresh else _load(video, mode)
        if cached:
            snap = _snapshot({
                'running': False, 'message': '已缓存', 'elapsed': cached.get('elapsed'),
                'rallies': cached.get('rallies') or [], 'cached': True,
            })
            snap['created'] = cached.get('created', '')
            snap['mode'] = mode
            snap['label'] = MODES[mode]
            return snap
        if not autostart:
            return {'running': False, 'message': '', 'error': '', 'elapsed': 0,
                    'rallies': [], 'cached': False, 'mode': mode, 'label': MODES[mode]}
        job = {'running': True, 'message': '排队中…', 'elapsed': 0,
               'error': '', 'rallies': [], 'cached': False, 'started': time.time()}
        _JOBS[key] = job

    def work():
        try:
            def on_progress(msg):
                job['message'] = str(msg)[:160]
                job['elapsed'] = round(time.time() - (job.get('started') or time.time()), 1)
            rallies, elapsed, src = compute(video, mode, on_progress)
            _save(video, mode, rallies, elapsed, src)
            job['rallies'] = rallies
            job['message'] = '完成'
        except Exception as e:
            job['error'] = str(e)[:300]
            job['message'] = '失败'
        finally:
            job['running'] = False
            job['elapsed'] = round(time.time() - (job.get('started') or time.time()), 1)

    threading.Thread(target=work, daemon=True).start()
    snap = _snapshot(job)
    snap['mode'] = mode
    snap['label'] = MODES[mode]
    return snap


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='朋友的切回合算法（命令行测试）')
    ap.add_argument('video')
    ap.add_argument('--mode', choices=sorted(MODES), default='classic')
    ap.add_argument('--refresh', action='store_true')
    args = ap.parse_args()
    r = status(args.video, args.mode, refresh=args.refresh)
    while r.get('running'):
        print(r.get('message'), flush=True)
        time.sleep(1.0)
        r = status(args.video, args.mode, autostart=False)
    if r.get('error'):
        print('失败：', r['error'])
    else:
        print('%s：%d 个回合' % (MODES[args.mode], len(r.get('rallies') or [])))
        for g in r.get('rallies') or []:
            print('%8.2f - %8.2f  %s' % (g['start'], g['end'], g['evidence_cn']))
