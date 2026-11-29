# -*- coding: utf-8 -*-
"""流式回合检测 v7

信号
----
* 近场运动量：只统计近处球场（y>=0.635）的帧差面积，排除远处球场的球员干扰
* 全场运动量：整块场地的帧差面积（近场球员跑到后场、身体被裁掉时作为补充）
* 音频 4 频段自适应抬升 → 击球候选

判据
----
1. 击球候选必须"近场有动作"：
      近场峰值 >= 0.030      或      （全场峰值 >= 0.060 且 近场 >= 0.018）
   这一条把别的场地的击球声挡掉（实测邻场击球占候选的 40%+）
2. 相邻击球间隔 > 4.6s 断链（人工标注里回合之间最小间隔 5.9s，
   回合内部 99% 的间隔 < 3.2s）
3. 链首尾吸收 1.6s 内的弱击球（发球/软挡）
4. 边界：起点 = 首拍 - 0.25s，终点 = 末拍 + 0.90s（对齐人工标注的中位偏差）
5. 段内"近场静默 >= 2s 且只有 <=1 拍"处切一刀，防止两个回合被噪声击球连起来

检测顺序
--------
从播放位置检测到片尾后，自动回到 0 继续，直到回到起点为止（整片扫完一圈）。
"""
import threading
import time

import cv2
import numpy as np

import hit_gap

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
FPS = 10.0
W, H = 640, 360
LAG = 0.3
THR = 20
MINAREA = 20

# 近场：网后沿以下，排除远处球场的球员
POLY_NEAR = np.array([[0.150, 0.635], [0.950, 0.635], [0.980, 1.000], [0.120, 1.000]], np.float32)
# 全场：原来的范围，用于补足近场球员跑到后场时被裁掉的画面
POLY_ALL = np.array([[0.345, 0.500], [0.885, 0.500], [0.945, 1.000], [0.345, 1.000]], np.float32)

AUDIO_HZ, WIN, HOP = 16000, 384, 160

STRENGTH = 1.10      # 音频击球强度门槛（相对局部背景）
NEAR_PEAK = 0.030    # 近场运动峰值（±0.5s）
ALL_PEAK = 0.060     # 全场运动峰值（近场被裁掉时的补充）
NEAR_MIN = 0.018     # 补充通道仍要求的近场活动
# 断链间隔不再拍脑袋：由 hit_gap 的 hazard 曲线推出（r=0.51 时 ≈4.3s，
# 音频召回提到 0.95 后自动收紧到 ≈2.3s，见 hit_gap.cut_point）
GAP = hit_gap.cut_point()
DOUBLE_SPAN = hit_gap.T_DOUBLE   # <0.45s 的两拍视为同一拍（双击/混响）
EDGE_SPAN = 1.6      # 链首尾吸收弱击球的时间范围
EDGE_PEAK = 0.010    # 边缘弱击球的近场峰值下限
PRE, POST = 0.25, 0.90
MIN_HITS = 2
MIN_SPAN = 0.6
MERGE_GAP = 1.0
VALLEY_LOW = 0.020   # 段内静默判定
VALLEY_RUN = 2.0
VALLEY_HITS = 1
VALLEY_MIN_SEG = 10.0  # 只有足够长的段才考虑切分（短段切开只会把回合切碎）
LIVE_GAP = 2.5       # 最近一拍多久之内算"比赛中"
OPEN_LAG = 1.2       # 末拍之后多久才认为这段结束（这之前只画虚线）
MAX_PULL = 3.2
ONSET_LOW = 0.012
ONSET_RUN = 0.8
PEAK_BIAS = 0.10     # 运动量窗口整体前移，补偿帧差与平滑的滞后


class DetectJob(threading.Thread):
    def __init__(self, path, start, end):
        super().__init__(daemon=True)
        self.path = path
        self.t0 = max(0.0, start)
        self.t1 = end
        # 先扫 [起点, 片尾]，再回到 0 扫到起点
        self.passes = [(self.t0, self.t1)]
        if self.t0 > 2.0:
            self.passes.append((0.0, self.t0))
        self.total = max(1e-3, sum(b - a for a, b in self.passes))

        self.pause = False
        self.stopped = False
        self.error = None
        self.procs = []
        self.vpass = 0
        self.apass = 0
        self.pass_start = self.passes[0][0]
        self.pass_end = self.passes[0][1]
        self.video_t = self.t0
        self.audio_t = self.t0
        self.done_video = False
        self.done_audio = False

        self.levels = []          # 当前音频 pass 的频谱
        self.rise_done = 0
        self.rises_by_pass = {0: [], 1: []}
        self.raw = []             # 当前视频 pass 的 (t, near, all)
        self.motion = []          # (t, near_smoothed)
        self.motion_all = []      # (t, all_smoothed)
        self._mt = np.zeros(0)
        self._mn = np.zeros(0)
        self._ma = np.zeros(0)
        self._raw_n = -1
        self._rise_arr = {}
        self._rise_n = {}
        self.segments = []
        self.gap = GAP           # 断链间隔（可由 hazard 的召回参数热更新）
        self.display_motion = []
        self.display_hits = []
        self._hit_shown = 0
        self._valid = []          # 通过门控的强击球点
        self._last_seg = None
        self.in_rally = False
        self.live = None
        self._m_lock = threading.RLock()
        self._a_lock = threading.RLock()
        self._finished = False

    # ---------- 解码 ----------
    def _video_reader(self):
        fsz = W * H
        masks = {}
        areas = {}
        for name, poly in (('near', POLY_NEAR), ('all', POLY_ALL)):
            m = np.zeros((H, W), np.uint8)
            px = np.round(poly * np.array([W, H])).astype(np.int32)
            cv2.fillPoly(m, [px], 255)
            masks[name] = m
            areas[name] = float((m > 0).sum())
        lag = int(round(LAG * FPS))
        for pi, (a, b) in enumerate(self.passes):
            if self.stopped:
                break
            with self._m_lock:
                self.vpass = pi
                self.pass_start, self.pass_end = a, b
                self.raw = []
                self.motion = []
                self.motion_all = []
                self._mt = np.zeros(0)
                self._mn = np.zeros(0)
                self._ma = np.zeros(0)
                self._raw_n = -1
                self.video_t = a
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a,
                   '-t', '%.3f' % max(0.1, b - a), '-i', self.path,
                   '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H),
                   '-pix_fmt', 'gray', '-f', 'rawvideo', '-']
            p = subprocess_popen(cmd)
            self.procs.append(p)
            buf, means = [], []
            i = 0
            try:
                while not self.stopped:
                    if self.pause:
                        time.sleep(0.1)
                        continue
                    raw = p.stdout.read(fsz)
                    if len(raw) < fsz:
                        break
                    fr = np.frombuffer(raw, np.uint8).reshape(H, W)
                    mi = float(fr.mean())
                    means.append(mi)
                    if len(means) > 300:
                        means.pop(0)
                    buf.append((fr.copy(), mi))
                    if len(buf) > lag:
                        old, om = buf.pop(0)
                        med = float(np.median(means))
                        cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
                        oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
                        d = cv2.absdiff(cur, oldc)
                        vals = []
                        for name in ('near', 'all'):
                            mm = ((d > THR) & (masks[name] > 0)).astype(np.uint8)
                            mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                            n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
                            s = 0
                            if n > 1:
                                ar = st[1:, cv2.CC_STAT_AREA]
                                s = int(ar[ar >= MINAREA].sum())
                            vals.append(s / areas[name])
                        with self._m_lock:
                            self.raw.append((a + i / FPS, vals[0], vals[1]))
                            self.video_t = min(b, a + i / FPS)
                    i += 1
            except Exception as e:
                self.error = 'video: ' + str(e)[:200]
            finally:
                try:
                    p.stdout.close()
                    p.wait(timeout=3)
                except Exception:
                    pass
        self.done_video = True

    def _audio_reader(self):
        win = np.hanning(WIN).astype(np.float32)
        freqs = np.fft.rfftfreq(WIN, 1 / AUDIO_HZ)
        masks = [(freqs >= lo) & (freqs < hi)
                 for lo, hi in ((900, 1900), (1900, 3200), (3200, 4700), (4700, 6800))]
        for pi, (a, b) in enumerate(self.passes):
            if self.stopped:
                break
            with self._a_lock:
                self.apass = pi
                self.levels = []
                self.rise_done = 0
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a,
                   '-to', '%.3f' % b, '-i', self.path, '-map', '0:a:0?', '-vn',
                   '-ac', '1', '-ar', str(AUDIO_HZ), '-f', 's16le', '-']
            p = subprocess_popen(cmd)
            self.procs.append(p)
            tail = np.zeros(WIN, np.float32)
            n_read = 0
            try:
                while not self.stopped:
                    if self.pause:
                        time.sleep(0.1)
                        continue
                    buf = p.stdout.read(HOP * 2 * 10)
                    if not buf:
                        break
                    x = np.frombuffer(buf, dtype='<i2').astype(np.float32)
                    data = np.concatenate([tail, x])
                    add = []
                    for s_ in range(0, len(data) - WIN + 1, HOP):
                        fr = data[s_:s_ + WIN] * win
                        pw = np.abs(np.fft.rfft(fr)) ** 2
                        vals = [float(10 * np.log10(1 + pw[m].mean())) for m in masks]
                        add.append((a + (n_read * HOP + WIN / 2) / AUDIO_HZ, vals))
                        n_read += 1
                    if add:
                        with self._a_lock:
                            self.levels.extend(add)
                    s = (len(data) - WIN) // HOP * HOP
                    tail = data[s + HOP:] if len(data) - s > HOP else data[s:]
                    self.audio_t = a + n_read * HOP / AUDIO_HZ
            except Exception as e:
                self.error = (self.error + ' ' if self.error else '') + 'audio: ' + str(e)[:200]
            finally:
                try:
                    p.stdout.close()
                    p.wait(timeout=3)
                except Exception:
                    pass
                self._compute_rises(all_items=True)
        self.done_audio = True

    # ---------- 信号整理 ----------
    def _smooth(self):
        with self._m_lock:
            if len(self.raw) == self._raw_n:
                return
            arr = sorted(self.raw, key=lambda x: x[0])
            self._raw_n = len(self.raw)
            n = len(arr)
            ts = np.fromiter((p[0] for p in arr), float, n)
            vn = np.fromiter((p[1] for p in arr), float, n)
            va = np.fromiter((p[2] for p in arr), float, n)
            self._mt, self._mn = ts, centered_mean(vn)
            self._ma = centered_mean(va)
            self.motion = list(zip(ts.tolist(), self._mn.tolist()))

    def _compute_rises(self, all_items=False):
        with self._a_lock:
            n = len(self.levels)
            if n <= self.rise_done:
                return
            out = self.rises_by_pass.setdefault(self.apass, [])
            i = self.rise_done
            while i < n:
                lo = max(0, i - 9)
                hi = max(lo + 1, i - 2)
                bg = np.median([self.levels[j][1] for j in range(lo, hi)], axis=0)
                bands = sorted(self.levels[i][1][k] - bg[k] for k in range(4))
                out.append((self.levels[i][0], bands[1], self.levels[i][1][1]))
                i += 1
                if not all_items and i % 400 == 0:
                    break
            self.rise_done = i

    def _mpeak(self, t, span=0.5):
        """击球附近的近场/全场运动峰值。
        帧差本身滞后约 0.3s、再加居中平滑，窗口整体前移 0.1s 与击球声对齐。"""
        with self._m_lock:
            if not len(self._mt):
                return 0.0, 0.0
            i0 = int(np.searchsorted(self._mt, t - span * 0.5 + PEAK_BIAS))
            i1 = int(np.searchsorted(self._mt, t + span * 1.5 + PEAK_BIAS, side='right'))
            if i1 <= i0:
                return 0.0, 0.0
            return float(self._mn[i0:i1].max()), float(self._ma[i0:i1].max())

    def _mmean_between(self, a, b):
        with self._m_lock:
            if not len(self._mt):
                return 0.0
            i0 = int(np.searchsorted(self._mt, a))
            i1 = int(np.searchsorted(self._mt, b, side='right'))
            if i1 <= i0:
                return 0.0
            return float(self._mn[i0:i1].mean())

    # ---------- 判据 ----------
    def _hits(self, until):
        with self._a_lock:
            rises = self.rises_by_pass.get(self.vpass, [])
            n = len(rises)
            if not n:
                return []
            if self._rise_n.get(self.vpass) != n:
                self._rise_arr[self.vpass] = np.array(rises, dtype=float)
                self._rise_n[self.vpass] = n
            arr = self._rise_arr[self.vpass]
        k = int(np.searchsorted(arr[:, 0], until, side='right'))
        arr = arr[:k]
        if not len(arr):
            return []
        t, rise = arr[:, 0], arr[:, 1]
        edges = np.arange(0, len(rise), 200)
        local = np.array([np.percentile(rise[max(kk - 180, 0):kk + 200], 90) for kk in edges])
        if len(edges) == 1:
            thr = np.array([max(7.0, 3.1 * local[0])])
        else:
            thr = np.maximum(7.0, 3.1 * np.interp(np.arange(len(rise)), edges, local))
        strength = rise / thr
        out = []
        last = -9.0
        for kk in np.flatnonzero(strength >= 1.0):
            if t[kk] - last < 0.21:
                if strength[kk] > out[-1][1]:
                    out[-1] = (float(t[kk]), float(strength[kk]))
            else:
                out.append((float(t[kk]), float(strength[kk])))
                last = t[kk]
        return out

    def _core(self, hits):
        core = []
        for t, s in hits:
            if s < STRENGTH:
                continue
            npk, apk = self._mpeak(t)
            if npk >= NEAR_PEAK or (apk >= ALL_PEAK and npk >= NEAR_MIN):
                core.append((t, s))
        # 0.45s 内不该有第二拍（人标最短间隔 0.54s）：留强的那一个
        if len(core) > 1:
            tt, ss = hit_gap.suppress_double([c[0] for c in core],
                                             [c[1] for c in core], DOUBLE_SPAN)
            core = list(zip(tt, ss))
        return core

    def _segment(self, hits, end_bound, final=False):
        core = self._core(hits)
        self._valid = core
        chains, cur = [], []
        for h in core:
            if cur and h[0] - cur[-1][0] > self.gap:
                chains.append(cur)
                cur = []
            cur.append(h)
        if cur:
            chains.append(cur)
        times = [h[0] for h in hits]
        segs = []
        for c in chains:
            if len(c) < MIN_HITS:
                continue
            a, b = c[0][0], c[-1][0]
            i = times.index(a)
            while i - 1 >= 0:
                t = times[i - 1]
                npk, _ = self._mpeak(t)
                if a - t > EDGE_SPAN or npk < EDGE_PEAK:
                    break
                a = t
                i -= 1
            j = times.index(b)
            while j + 1 < len(times):
                t = times[j + 1]
                npk, _ = self._mpeak(t)
                if t - b > EDGE_SPAN or npk < EDGE_PEAK:
                    break
                b = t
                j += 1
            if b - a < MIN_SPAN:
                continue
            segs.append(dict(start=max(self.pass_start, a - PRE),
                             end=min(end_bound, b + POST),
                             hits=len(c), last=b))
        out = []
        for s in sorted(segs, key=lambda x: x['start']):
            if out and s['start'] - out[-1]['end'] <= MERGE_GAP:
                out[-1]['end'] = max(out[-1]['end'], s['end'])
                out[-1]['hits'] += s['hits']
                out[-1]['last'] = max(out[-1]['last'], s['last'])
            else:
                out.append(s)
        out = self._split_valleys(out, final)
        self._last_seg = None
        for g in out:
            g['duration'] = round(g['end'] - g['start'], 2)
            mot = self._mmean_between(g['start'], g['end'])
            g['motion'] = round(mot, 4)
            g['intensity'] = round(min(1.5, mot / 0.04), 2)
            g['score'] = round(g['duration'] * g['intensity'], 1)
        return out

    def _split_valleys(self, segs, final):
        """段内长时间没动作且几乎没有击球 → 在两段之间切一刀"""
        out = []
        for g in segs:
            a, b = g['start'], g['end']
            if b - a < VALLEY_MIN_SEG:
                out.append(g)
                continue
            with self._m_lock:
                i0 = int(np.searchsorted(self._mt, a + 0.4))
                i1 = int(np.searchsorted(self._mt, b - 0.4))
                ts = self._mt[i0:i1]
                vs = self._mn[i0:i1]
            best = None
            s = None
            for k in range(len(vs)):
                if vs[k] < VALLEY_LOW:
                    if s is None:
                        s = k
                    if ts[k] - ts[s] >= VALLEY_RUN:
                        if best is None or (ts[k] - ts[s]) > (ts[best[1]] - ts[best[0]]):
                            best = (s, k)
                else:
                    s = None
            if best is not None:
                t0, t1 = float(ts[best[0]]), float(ts[best[1]])
                nh = sum(1 for t, _ in self._valid if t0 <= t <= t1)
                cut = (t0 + t1) / 2
                if nh <= VALLEY_HITS and cut - a >= 1.2 and b - cut >= 1.2:
                    out.append(dict(start=round(a, 2), end=round(cut, 2),
                                    hits=g['hits'], last=g['last']))
                    out.append(dict(start=round(cut, 2), end=round(b, 2),
                                    hits=g['hits'], last=g['last']))
                    continue
            out.append(g)
        return out

    def _live_range(self, hits):
        v = self._valid
        if not v:
            return None
        i = len(v) - 1
        while i > 0 and v[i][0] - v[i - 1][0] <= self.gap:
            i -= 1
        a = v[i][0] - PRE
        a = max(a, v[i][0] - MAX_PULL, self.pass_start)
        end = min(self.video_t, v[-1][0] + POST)
        if end - a < 0.4:
            return None
        return dict(start=round(a, 2), end=round(end, 2))

    # ---------- 写回 ----------
    def _publish(self, final=False):
        try:
            import app_server
        except Exception:
            return
        st = app_server.get_state(self.path)
        a, b = self.pass_start, max(self.video_t, self.pass_start)
        keep = []
        for g in st['auto']:
            if g['end'] <= a + 0.05 or g['start'] >= b - 0.05:
                keep.append(dict(g))
            elif g['start'] < a - 0.05:
                keep.append(dict(g))          # 跨过起点：保留旧起点
        for seg in self.segments:
            if seg['end'] <= a or seg['start'] >= b:
                continue
            if not final and seg['last'] + OPEN_LAG > self.video_t:
                continue                       # 还没结束，先不写死
            keep.append({k: v for k, v in seg.items() if k != 'last'})
        keep.sort(key=lambda x: x['start'])
        merged = []
        for g in keep:
            if merged and g['start'] <= merged[-1]['end']:
                m = merged[-1]
                if g['end'] > m['end']:
                    m['end'] = g['end']
                    m['duration'] = round(m['end'] - m['start'], 2)
                    m['score'] = round(m['duration'] * m.get('intensity', 1), 1)
                m['hits'] = max(m.get('hits', 0), g.get('hits', 0))
                m['intensity'] = max(m.get('intensity', 1), g.get('intensity', 1))
            else:
                merged.append(dict(g))
        with app_server.STATE_LOCK:
            st['auto'] = merged
            # 检测到的击球点：只替换当前 pass 已处理的那一段，其余保留
            hits = [h for h in (st.get('auto_hits') or [])
                    if h[0] < a - 0.05 or h[0] > b + 0.05]
            for t, s in self._valid:
                if a - 0.05 <= t <= b + 0.05:
                    hits.append([round(t, 2), round(float(s), 2)])
            hits.sort(key=lambda x: x[0])
            st['auto_hits'] = hits
            st['detectedUntil'] = round(max(st.get('detectedUntil', 0), self.video_t), 1)

    def _done_seconds(self):
        done = 0.0
        for i, (a, b) in enumerate(self.passes):
            if i < self.vpass:
                done += b - a
            elif i == self.vpass:
                done += max(0.0, min(b, self.video_t) - a)
        return done

    def _recalc(self, final=False):
        self._smooth()
        self._compute_rises(final)
        if self.video_t <= self.pass_start and not self.raw:
            return
        all_hits = self._hits(self.video_t)
        if len(all_hits) > self._hit_shown:
            self.display_hits.extend([(t, round(s, 2)) for t, s in all_hits[self._hit_shown:]])
            self._hit_shown = len(all_hits)
        self.segments = self._segment(all_hits, self.video_t, final)
        last = self._valid[-1][0] if self._valid else -1e9
        self.in_rally = bool(self.video_t - last <= LIVE_GAP)
        self.live = self._live_range(all_hits) if self.in_rally else None
        self._publish(final)

    # ---------- 主循环 ----------
    def run(self):
        try:
            t1 = threading.Thread(target=self._video_reader, daemon=True)
            t2 = threading.Thread(target=self._audio_reader, daemon=True)
            t1.start()
            t2.start()
            last = 0.0
            last_save = time.time()
            while not self.stopped:
                if self.pause:
                    time.sleep(0.15)
                    continue
                if time.time() - last > 0.9:
                    self._recalc()
                    last = time.time()
                if time.time() - last_save > 10:
                    try:
                        import app_server
                        app_server.save_state()
                    except Exception:
                        pass
                    last_save = time.time()
                if self.done_video and self.done_audio:
                    break
                time.sleep(0.05)
            self._recalc(final=True)
            self.in_rally = False
            import app_server
            app_server.save_state()
        except Exception as e:
            self.error = str(e)[:300]
        finally:
            self._finished = True
            self.in_rally = False
            for p in self.procs:
                try:
                    p.kill()
                except Exception:
                    pass

    def kill(self):
        self.stopped = True
        for p in self.procs:
            try:
                p.kill()
            except Exception:
                pass

    def status(self, after_seg=0, after_hit=0, after_mot=0):
        with self._m_lock:
            motion = self.display_motion[after_mot:]
            n_mot = len(self.display_motion)
        hits = self.display_hits[after_hit:]
        prog = min(1.0, max(0.0, self._done_seconds() / self.total))
        return dict(running=not self._finished, paused=self.pause,
                    progress=round(prog, 4), processed=round(self.video_t, 1),
                    start=self.t0, end=self.t1, error=self.error,
                    in_rally=bool(self.in_rally and not self._finished),
                    live=self.live,
                    hits=hits, motion=motion,
                    n_hit=len(self.display_hits), n_mot=n_mot,
                    wrap=len(self.passes) > 1, pass_i=self.vpass)


def trailing_mean(v, w=5):
    n = len(v)
    if not n:
        return v
    c = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(n)
    lo = np.maximum(0, idx - w + 1)
    return (c[idx + 1] - c[lo]) / (idx + 1 - lo)


def centered_mean(v, w=5):
    """居中滑动平均：帧差本身滞后约 0.3s，居中平滑让运动量和击球声对齐"""
    n = len(v)
    if n < 3:
        return v
    pad = w // 2
    p = np.pad(v, (pad, pad), mode='edge')
    return np.convolve(p, np.ones(w) / w, mode='valid')[:n]


def subprocess_popen(cmd):
    import subprocess
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
