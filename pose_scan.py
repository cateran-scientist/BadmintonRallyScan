# -*- coding: utf-8 -*-
"""机标菜单里的「人形检测」：按区间扫视频，跑第二步两个变体（640+320 / 640+256）。

和 `rally_stream.DetectJob` 的关系
----------------------------------
* **不是**机标扫描的一部分：它不改击球、回合、信号轨道，只产出人形数据。
  机标扫描仍然按原来的速度跑；人形检测是菜单里单独一个按钮（2026-12-10 用户拍板）。
* 算法一行都不在这里 —— 第一步 / 第二步 / 骨架去重 / 脚点全在 `pose_stage.PoseStage`，
  离线实验 `pose_exp.py` 与这里共用同一份。
* 本模块只负责「解码原始分辨率彩色帧 → 喂给 PoseStage → 攒结果 → 定期交出去落盘」。

落盘格式与 `pose_exp_results.json` 同形（`people[变体] = [[t, [行...]], ...]`），
页面 `ensureVariantTracks` 不用改就能吃；追踪（匈牙利 / 物理极限 / 出生门）仍在页面里算。
"""
import math
import os
import threading
import time

import cv2
import numpy as np

import pose_stage as PS

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
FPS = 30.0
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')


def _popen(cmd):
    import subprocess
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)


class PoseScanJob(threading.Thread):
    """扫若干区间，产出 {变体: [[t, rows], ...]}。

    ranges   = [(起, 止), ...]，视频本地时间（秒）。作业内部一律用本地时间，
               写回时要不要 +offset 由调用方（app_server）决定。
    vid_size = (宽, 高)，原始分辨率；第二步要从原图裁图，不能用缩放后的画面。
    on_flush = 回调 `fn(job)`，把当前攒到的结果交出去落盘（作业结束前会调最后一次）。
    """

    def __init__(self, path, ranges, vid_size=(1920, 1080), variants=None,
                 court=None, on_flush=None, flush_every=20.0, device='GPU'):
        super().__init__(daemon=True)
        self.path = path
        self.vid_w, self.vid_h = int(vid_size[0]), int(vid_size[1])
        self.variants = list(variants or PS.VARIANTS)
        self.court = court
        self.on_flush = on_flush
        self.flush_every = float(flush_every)
        self.device = device
        self.ranges = []
        for it in (ranges or []):
            try:
                a = max(0.0, float(it[0]))
                b = float(it[1])
            except (TypeError, ValueError, IndexError):
                continue
            if b - a > 0.05:
                self.ranges.append((a, b))
        self.total = max(1e-3, sum(b - a for a, b in self.ranges))

        self.rows = {v: [] for v in self.variants}      # [变体] -> [[t, rows], ...]
        self.drops = {v: [] for v in self.variants}     # [变体] -> [[t, drops], ...]
        self.miss = []                                   # 第二步在裁图里一个人都没找到
        self.cov = []                                    # 已扫过的区间 [(a, b)]
        self.n_frames = 0
        self.n_people = {v: 0 for v in self.variants}
        self.ms = {v: 0.0 for v in self.variants}
        self.ms1 = 0.0

        self.t = self.ranges[0][0] if self.ranges else 0.0
        self.range_i = 0
        self.pause = False
        self.stopped = False
        self.error = None
        self.done = False
        self._lock = threading.RLock()
        self._last_flush = time.time()
        self.procs = []

    # ---------- 落盘 ----------
    def _flush(self, force=False):
        if not self.on_flush:
            return
        now = time.time()
        if not force and now - self._last_flush < self.flush_every:
            return
        self._last_flush = now
        try:
            with self._lock:
                self.on_flush(self)
        except Exception as e:          # 落盘失败不许把扫描带崩
            self.error = 'flush: ' + str(e)[:200]

    def snapshot(self):
        """当前攒到的结果（拷贝一份，交给落盘方）。

        cov 里**含正在扫的那一段已扫到的部分** —— 落盘方按 cov 覆盖旧数据，
        少了这一段就会出现「同一条时间戳新旧两份」并存。
        """
        with self._lock:
            cov = list(self.cov)
            if self.range_i < len(self.ranges) and not self.done:
                a, b = self.ranges[self.range_i]
                if self.t > a:
                    cov.append((a, min(b, self.t)))
            return ({v: list(self.rows[v]) for v in self.variants},
                    {v: list(self.drops[v]) for v in self.variants},
                    list(self.miss), cov)

    # ---------- 主循环 ----------
    def run(self):
        try:
            stage = PS.PoseStage(MODELS_DIR, self.variants, self.device,
                                 vid_size=(self.vid_w, self.vid_h))
            stage.set_court(self.court)
        except Exception as e:
            self.error = 'init: ' + str(e)[:200]
            self.done = True
            return

        fsz = self.vid_w * self.vid_h * 3
        for ri, (a, b) in enumerate(self.ranges):
            if self.stopped:
                break
            self.range_i = ri
            self.t = a
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error',
                   '-ss', '%.3f' % a, '-t', '%.3f' % max(0.1, b - a),
                   '-i', self.path,
                   '-vf', 'fps=%g' % FPS,          # 不缩放：第二步要从原图裁图
                   '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
            try:
                p = _popen(cmd)
            except Exception as e:
                self.error = 'ffmpeg: ' + str(e)[:200]
                break
            self.procs.append(p)
            i = 0
            finished = False
            try:
                while not self.stopped:
                    if self.pause:
                        time.sleep(0.1)
                        continue
                    raw = p.stdout.read(fsz)
                    if len(raw) < fsz:
                        finished = True
                        break
                    fr = np.frombuffer(raw, np.uint8).reshape(self.vid_h, self.vid_w, 3)
                    t = a + i / FPS
                    res, ms1 = stage.process(fr)
                    with self._lock:
                        self.ms1 += ms1
                        for v in self.variants:
                            people, drops, miss, call, ms2 = res[v]
                            self.rows[v].append([round(t, 3), PS.row_of(people)])
                            if drops:
                                self.drops[v].append([round(t, 3), drops])
                            self.n_people[v] += len(people)
                            self.ms[v] += ms2
                            for m in miss:
                                self.miss.append({'t': round(t, 3), 'variant': v, **m})
                        self.n_frames += 1
                        self.t = min(b, a + (i + 1) / FPS)
                    i += 1
                    self._flush()
            except Exception as e:
                self.error = 'scan: ' + str(e)[:200]
            finally:
                try:
                    p.stdout.close()
                    p.wait(timeout=3)
                except Exception:
                    pass
            with self._lock:
                end = b if (finished and not self.error) else max(a, min(b, self.t))
                self.cov.append((a, max(a, end)))
            self._flush(force=True)
        self.done = True
        self._flush(force=True)

    def kill(self):
        self.stopped = True
        for p in self.procs:
            try:
                p.kill()
            except Exception:
                pass

    # ---------- 进度 ----------
    def status(self):
        with self._lock:
            done_s = sum(max(0.0, min(b, self.t) - a)
                         for a, b in self.ranges[:self.range_i])
            if self.range_i < len(self.ranges):
                a, b = self.ranges[self.range_i]
                done_s += max(0.0, min(b, self.t) - a)
            return {
                'exists': True,
                'job_path': self.path,
                'running': not self.done and not self.stopped,
                'paused': bool(self.pause),
                'stopped': bool(self.stopped),
                'done': bool(self.done),
                'error': self.error,
                't': round(self.t, 2),
                'ranges': [list(r) for r in self.ranges],
                'range_i': self.range_i,
                'progress': round(min(1.0, done_s / self.total), 4),
                'frames': self.n_frames,
                'people': dict(self.n_people),
                'miss': len(self.miss),
                'cov': [list(c) for c in self.cov],
                'variants': list(self.variants),
            }
