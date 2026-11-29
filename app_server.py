# -*- coding: utf-8 -*-
"""羽毛球视频回合自动检测 —— 本地服务

功能：
  · 打开本地视频（HTTP Range 流式播放，HEVC 自动生成 H.264 代理）
  · 记住每个视频的播放位置/时间轴视图/人工标记/自动检测结果
  · 从当前位置开始的流式自动检测（进度、暂停、终止、实时出结果）
  · 人工标记导出（带视频来源）、回合片段导出、在文件夹中显示

启动：双击 run_annotator.bat
"""
import hashlib
import base64
import ctypes
import glob
import json
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote, unquote

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(ROOT, 'app_state.json')
STATE_BACKUP_DIR = os.path.join(ROOT, 'state_backups')
CACHE_DIR = os.path.join(ROOT, 'cache')
LABEL_DIR = os.path.join(ROOT, 'manual_labels')
FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
FFPROBE = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffprobe.exe'
HOST = '0.0.0.0'            # 绑所有网卡，局域网设备才能访问
LOOPBACK = '127.0.0.1'      # 健康检查 / 本机浏览器走环回
PORT_DEFAULT = 8766

# ---------------- 检测参数（与 v4 离线算法一致） ----------------
FPS = 10.0
W, H = 640, 360
LAG = 0.3
THR = 20
MINAREA = 20
POLY = np.array([[0.345, 0.50], [0.885, 0.50], [0.945, 1.0], [0.345, 1.0]], np.float32)
AUDIO_HZ, WIN, HOP = 16000, 384, 160
HIT_GATE = 0.034
CHAIN_GAP = 4.2
SPLIT_GAP = 2.0
SPLIT_MOTION = 0.034
MIN_HITS = 4
MIN_SPAN = 2.0
SEG_MOTION = 0.040
PRE, POST = 0.4, 1.0

STATE_LOCK = threading.RLock()
SAVE_LOCK = threading.Lock()
STATE = {}
TOKENS = {}          # token -> path
CURRENT = {'path': None}
JOB = None
PROXY = {'running': False, 'progress': 0.0, 'path': None, 'error': None, 'token': None}
CLIP_LOCK = threading.Lock()
CLIP = {'running': False, 'progress': 0.0, 'path': None, 'error': None,
        'name': None, 'key': None, 'cached': False}


def load_state():
    try:
        with open(STATE_FILE, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


BACKUP_LOCK = threading.Lock()
BACKUP_EVERY = 300.0          # 最多每 5 分钟留一份历史快照
BACKUP_KEEP = 60              # 约 5 小时
_last_backup_at = 0.0


def backup_state_file(force=False):
    """在覆盖状态文件前留一份快照，防止一次误写把人工数据永久覆盖。"""
    global _last_backup_at
    with BACKUP_LOCK:
        now = time.time()
        if not force and now - _last_backup_at < BACKUP_EVERY:
            return
        if not os.path.exists(STATE_FILE):
            return
        try:
            os.makedirs(STATE_BACKUP_DIR, exist_ok=True)
            stamp = time.strftime('%Y%m%d-%H%M%S', time.localtime(now))
            dest = os.path.join(STATE_BACKUP_DIR, 'app_state-%s.json' % stamp)
            if not os.path.exists(dest):
                shutil.copy2(STATE_FILE, dest)
            _last_backup_at = now
            old = sorted(glob.glob(os.path.join(STATE_BACKUP_DIR, 'app_state-*.json')))
            for path in old[:-BACKUP_KEEP]:
                try:
                    os.remove(path)
                except OSError:
                    pass
        except Exception:
            pass


def manual_drop_blocked(cur, new, force=False):
    """人标数量骤降通常意味着前端拿错状态或误操作。

    允许逐条减少，但拒绝「从 >=8 条一次掉到不足 1/4」的写入；
    确实要清空时显式传 force=true。
    """
    if force:
        return False
    old_n, new_n = len(cur or []), len(new or [])
    return old_n >= 8 and new_n <= max(2, old_n // 4)


def hits_drop_blocked(cur, new, force=False):
    """击球标记同样防止被旧页面整批覆盖。"""
    if force:
        return False
    old_n, new_n = len(cur or []), len(new or [])
    return old_n >= 20 and new_n <= max(2, old_n // 4)


def save_state():
    backup_state_file()
    with SAVE_LOCK:
        with STATE_LOCK:
            data = json.dumps(STATE, ensure_ascii=False, default=float)
        tmp = STATE_FILE + '.tmp'
        for _ in range(6):
            try:
                with open(tmp, 'w', encoding='utf-8') as f:
                    f.write(data)
                os.replace(tmp, STATE_FILE)
                break
            except Exception:
                time.sleep(0.05)


def key_of(path):
    return os.path.normcase(os.path.abspath(path))


def blank_state(path):
    return dict(path=path, time=0.0, viewStart=0.0, viewSpan=0.0,
                manual=[], auto=[], detectedUntil=0.0, hits=[], neg_hits=[], auto_hits=[], updated='')


def get_state(path):
    k = key_of(path)
    with STATE_LOCK:
        if k not in STATE:
            STATE[k] = blank_state(os.path.abspath(path))
        st = STATE[k]
        # 兼容旧的状态文件（没有 hits / neg_hits / auto_hits 字段）
        for f, d in (('manual', []), ('auto', []), ('hits', []), ('neg_hits', []), ('auto_hits', []),
                     ('time', 0.0), ('viewStart', 0.0), ('viewSpan', 0.0),
                     ('detectedUntil', 0.0), ('updated', '')):
            if f not in st:
                st[f] = d
        return st


def bootstrap_annot(path):
    """对 annot.mp4 预置已有的离线人工标记与 v4 检测结果"""
    k = key_of(path)
    with STATE_LOCK:
        if k in STATE and STATE[k]['manual']:
            return
    base = os.path.dirname(os.path.abspath(path))
    manual_csv = os.path.join(ROOT, 'sig', 'manual.csv')
    seg_json = os.path.join(ROOT, 'sig', 'segments.json')
    if not (os.path.exists(manual_csv) and os.path.exists(seg_json)):
        return
    import csv
    manual = []
    try:
        with open(manual_csv, encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                manual.append([round(float(r['start_s']), 2), round(float(r['end_s']), 2)])
    except Exception:
        return
    auto = []
    st = get_state(path)
    with STATE_LOCK:
        st['manual'] = manual
        st['auto'] = auto
        st['detectedUntil'] = 0.0
    save_state()


def probe(path):
    r = subprocess.run([FFPROBE, '-v', 'error', '-show_entries',
                        'format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate',
                        '-of', 'json', path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300])
    j = json.loads(r.stdout or '{}')
    dur = float(j.get('format', {}).get('duration') or 0)
    v = next((s for s in j.get('streams', []) if s.get('codec_type') == 'video'), {})
    a = next((s for s in j.get('streams', []) if s.get('codec_type') == 'audio'), None)
    fps = 0.0
    try:
        num, den = (v.get('avg_frame_rate') or '0/0').split('/')
        if float(den):
            fps = round(float(num) / float(den), 3)
    except Exception:
        pass
    return dict(duration=round(dur, 3), vcodec=v.get('codec_name', ''),
                width=v.get('width', 0), height=v.get('height', 0), fps=fps,
                has_audio=a is not None, acodec=(a or {}).get('codec_name', ''))


def playable(info):
    vok = info['vcodec'] in ('h264', 'vp8', 'vp9', 'av1')
    aok = (not info['has_audio']) or info['acodec'] in ('aac', 'mp3', 'opus', 'vorbis', 'flac')
    return bool(vok and aok)


def token_for(path):
    t = hashlib.sha1(key_of(path).encode()).hexdigest()[:12]
    TOKENS[t] = path
    return t


# ---------------- 流式检测 ----------------
# 以脚本方式启动时本模块名为 __main__，让 rally_stream 里的
# `import app_server` 复用同一个模块，避免出现两份独立 STATE。
sys.modules.setdefault('app_server', sys.modules[__name__])
from rally_stream import DetectJob


# ---------------- 代理转码 ----------------
def build_proxy(path):
    os.makedirs(CACHE_DIR, exist_ok=True)
    out = os.path.join(CACHE_DIR, hashlib.sha1(key_of(path).encode()).hexdigest()[:16] + '.mp4')
    PROXY.update(running=True, progress=0.0, path=None, error=None, token=None)
    if os.path.exists(out) and os.path.getsize(out) > 1024 * 1024:
        PROXY.update(running=False, progress=1.0, path=out, token=token_for(out))
        return

    def work():
        try:
            info = probe(path)
            dur = info['duration'] or 1.0
            base = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-i', path,
                    '-vf', 'scale=-2:720', '-c:a', 'aac', '-b:a', '128k',
                    '-movflags', '+faststart', '-progress', 'pipe:1', out]
            cmd = base[:6] + ['-c:v', 'h264_qsv', '-global_quality', '24'] + base[6:]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, bufsize=1)
            for line in p.stdout:
                if line.startswith('out_time_ms='):
                    try:
                        PROXY['progress'] = min(0.99, int(line.split('=')[1]) / 1e6 / dur)
                    except Exception:
                        pass
            p.wait()
            if p.returncode != 0:
                cmd = base[:6] + ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24'] + base[6:]
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
                for line in p.stdout:
                    if line.startswith('out_time_ms='):
                        try:
                            PROXY['progress'] = min(0.99, int(line.split('=')[1]) / 1e6 / dur)
                        except Exception:
                            pass
                p.wait()
            if p.returncode == 0 and os.path.exists(out):
                PROXY.update(running=False, progress=1.0, path=out, token=token_for(out))
            else:
                PROXY.update(running=False, error='转码失败')
        except Exception as e:
            PROXY.update(running=False, error=str(e)[:200])

    threading.Thread(target=work, daemon=True).start()


# ---------------- 片段导出 / 剪贴板 ----------------
def clip_path_of(path, a, e2):
    outdir = os.path.join(os.path.dirname(path), 'rallies')
    os.makedirs(outdir, exist_ok=True)
    name = '%s_%05.1f-%05.1f.mp4' % (
        os.path.splitext(os.path.basename(path))[0], a, e2)
    return outdir, os.path.join(outdir, name)


def encode_clip(path, a, e2):
    """导出 [a, e2] 片段为微信可直接发送的 H.264/AAC mp4，带进度"""
    outdir, out = clip_path_of(path, a, e2)
    dur = max(0.3, e2 - a)
    with CLIP_LOCK:
        CLIP.update(running=True, progress=0.0, path=None, error=None,
                    name=os.path.basename(out), key=(path, a, e2), cached=False)

    def run(cmd):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, bufsize=1)
        for line in p.stdout:
            if line.startswith('out_time_us=') or line.startswith('out_time_ms='):
                try:
                    us = int(line.split('=')[1])
                    CLIP['progress'] = max(CLIP['progress'],
                                           min(0.99, us / 1e6 / dur))
                except Exception:
                    pass
        err = p.stderr.read() if p.stderr else ''
        p.wait()
        return p.returncode, err

    base = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-nostats',
            '-ss', '%.2f' % a, '-t', '%.2f' % dur, '-i', path,
            '-vf', 'scale=-2:720:flags=fast_bilinear', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
            '-progress', 'pipe:1', out]
    rc, err = run(base[:16] + ['-c:v', 'h264_qsv', '-global_quality', '24'] + base[16:])
    if rc != 0:
        rc, err = run(base[:16] + ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22'] + base[16:])
    if rc != 0 or not os.path.exists(out):
        raise RuntimeError((err or '导出失败').strip()[:200])
    with CLIP_LOCK:
        CLIP.update(path=out, progress=1.0, running=False, error=None)
    return out, outdir


def copy_file_to_clipboard(paths):
    """把一个/多个文件写入 Windows 剪贴板（CF_HDROP），可直接粘贴到微信。
    路径用 JSON+base64 传参，避免中文/空格/引号乱码。"""
    if isinstance(paths, (str, bytes)):
        paths = [paths]
    files = [os.path.abspath(p) for p in (paths or []) if p and os.path.exists(p)]
    if not files:
        return False, '没有可复制的文件'
    b64 = base64.b64encode(json.dumps(files, ensure_ascii=False).encode('utf-8')).decode('ascii')
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "$j=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('%s'))|ConvertFrom-Json;"
        "for($i=0;$i -lt 6;$i++){"
        " try{$c=New-Object System.Collections.Specialized.StringCollection;"
        " foreach($p in $j){[void]$c.Add([string]$p)};"
        " [System.Windows.Forms.Clipboard]::SetFileDropList($c);"
        " [Console]::Out.WriteLine('OK');exit 0"
        " }catch{Start-Sleep -Milliseconds 150}};"
        "[Console]::Out.WriteLine('FAIL:'+$Error[0].Exception.Message)" % b64
    )
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', ps],
                           capture_output=True, text=True, timeout=60,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        out = (r.stdout or '').strip()
        if 'OK' in out:
            return True, ''
        return False, (out or (r.stderr or '').strip() or '复制失败')[:200]
    except Exception as e:
        return False, str(e)[:200]


# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    server_version = 'BadmintonRally/1.0'

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, default=float).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode('utf-8'))
        except Exception:
            return {}

    # ---- 静态文件 / 视频流 ----
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == '/api/state':
            return self.api_state()
        if u.path == '/api/detect/status':
            return self.api_detect_status(q)
        if u.path == '/api/friend':
            return self.api_friend(q)
        if u.path == '/api/proxy/status':
            return self._json(PROXY)
        if u.path == '/api/clip/status':
            return self._json(dict(CLIP))
        if u.path == '/api/manual/export':
            return self.api_export_manual()
        if u.path == '/video':
            tok = (q.get('token') or [''])[0]
            path = TOKENS.get(tok)
            if not path or not os.path.isfile(path):
                self.send_error(404, 'video token invalid')
                return
            return self.serve_file(path, stream=True)
        if u.path in ('/', ''):
            return self.serve_file(os.path.join(ROOT, 'index.html'))
        if u.path.startswith('/api/'):
            return self._json({'error': 'not found'}, 404)
        path = os.path.join(ROOT, unquote(u.path).lstrip('/').replace('/', os.sep))
        if not os.path.isfile(path):
            self.send_error(404)
            return
        return self.serve_file(path)

    def do_POST(self):
        u = urlparse(self.path)
        b = self._body()
        if u.path == '/api/open':
            return self.api_open(b)
        if u.path == '/api/state':
            return self.api_save_state(b)
        if u.path == '/api/detect/start':
            return self.api_detect_start(b)
        if u.path == '/api/detect/pause':
            return self.api_detect_pause(b)
        if u.path == '/api/detect/stop':
            return self.api_detect_stop()
        if u.path == '/api/auto/clear':
            return self.api_clear_auto()
        if u.path == '/api/manual':
            return self.api_manual(b)
        if u.path == '/api/proxy/build':
            return self.api_proxy_build()
        if u.path == '/api/clip':
            return self.api_clip(b)
        if u.path == '/api/clip/start':
            return self.api_clip_start(b)
        if u.path == '/api/clipboard':
            return self.api_clipboard(b)
        if u.path == '/api/reveal':
            return self.api_reveal(b)
        return self._json({'error': 'not found'}, 404)

    # ---- 具体 API ----
    def api_open(self, b):
        global JOB
        if JOB and not JOB._finished:
            return self._json({'cancelled': True, 'error': '检测进行中，请先终止检测'}, 409)
        path = b.get('path')
        err = ''
        if not path:
            path, err = self.ask_video()
        if not path or not os.path.isfile(path):
            return self._json({'cancelled': True, 'error': err})
        path = os.path.abspath(path)
        CURRENT['path'] = path
        with STATE_LOCK:
            STATE['__last__'] = path
        save_state()
        info = probe(path)
        st = get_state(path)
        if os.path.normcase(path) == os.path.normcase(os.path.join(ROOT, 'annot.mp4')):
            bootstrap_annot(path)
            st = get_state(path)
        tok = token_for(path)
        proxy_path = os.path.join(CACHE_DIR,
                                  hashlib.sha1(key_of(path).encode()).hexdigest()[:16] + '.mp4')
        proxy_token = token_for(proxy_path) if os.path.exists(proxy_path) else None
        with STATE_LOCK:
            state_out = dict(time=st.get('time', 0), viewStart=st.get('viewStart', 0),
                             viewSpan=st.get('viewSpan', 0), manual=st['manual'],
                             auto=st['auto'], detectedUntil=st.get('detectedUntil', 0),
                             hits=st['hits'], neg_hits=st['neg_hits'], auto_hits=st['auto_hits'])
        self._json(dict(cancelled=False, path=path, name=os.path.basename(path),
                        token=tok, video=info, playable=playable(info), state=state_out,
                        proxyToken=proxy_token))

    def ask_video(self):
        """用 Windows 原生文件对话框选视频（不依赖 tkinter，可置顶显示）。
        返回 (路径, 错误信息)；用户取消时两者都为空。"""
        # 对话框只可能出现在服务器这台机器的屏幕上，远程客户端点了会一直等
        if not is_local_addr(self.client_address[0]):
            return '', ('「打开视频」的文件对话框只会弹在运行服务的电脑（%s）上。'
                        '请在 %s 上打开一次视频，之后其他设备访问会自动载入同一个视频。'
                        % (host_name() or '本机', host_name() or '本机'))
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$f=New-Object System.Windows.Forms.Form;"
            "$f.TopMost=$true;$f.ShowInTaskbar=$false;"
            "$f.WindowState=[System.Windows.Forms.FormWindowState]::Minimized;"
            "$d=New-Object System.Windows.Forms.OpenFileDialog;"
            "$d.Title='选择羽毛球视频';"
            "$d.Filter='视频|*.mp4;*.mov;*.mkv;*.avi;*.m4v;*.ts|所有文件|*.*';"
            "if($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK)"
            "{[Console]::Out.WriteLine($d.FileName)};"
            "$f.Dispose()"
        )
        try:
            r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', ps],
                               capture_output=True, text=True, timeout=900,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if r.returncode != 0:
                msg = (r.stderr or '打开文件对话框失败').strip()
                return '', msg[:300]
            lines = [l.strip() for l in (r.stdout or '').splitlines() if l.strip()]
            return (lines[-1] if lines else ''), ''
        except Exception as e:
            return '', '打开文件对话框失败：%s' % e

    def api_friend(self, q):
        """朋友的 badminton.audio_hits 识别出的击球点（按视频缓存，首次约 1~3s）"""
        path = CURRENT.get('path')
        if not path:
            return self._json({'hits': []})
        use_cache = (q.get('refresh') or ['0'])[0] not in ('1', 'true')
        try:
            import friend_hits
            hits = friend_hits.get(path, use_cache=use_cache)
        except Exception as e:
            return self._json({'hits': [], 'error': str(e)[:200]})
        return self._json({'hits': hits, 'n': len(hits)})

    def api_state(self):
        path = CURRENT.get('path')
        if not path:
            return self._json(dict(open=False, last=STATE.get('__last__')))
        st = get_state(path)
        with STATE_LOCK:
            out = dict(open=True, path=path, name=os.path.basename(path),
                       time=st.get('time', 0), viewStart=st.get('viewStart', 0),
                       viewSpan=st.get('viewSpan', 0), manual=st['manual'],
                       auto=st['auto'], detectedUntil=st.get('detectedUntil', 0),
                       hits=st['hits'], neg_hits=st['neg_hits'], auto_hits=st['auto_hits'])
        return self._json(out)

    def api_save_state(self, b):
        path = b.get('path') or CURRENT.get('path')
        if not path:
            return self._json({'ok': False})
        st = get_state(path)
        if 'manual' in b and manual_drop_blocked(st['manual'], b['manual'], b.get('force')):
            return self._json({
                'error': '人标回合从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['manual']), len(b['manual'])),
                'manual': len(st['manual']), 'incoming': len(b['manual'])
            }, 409)
        if 'hits' in b and hits_drop_blocked(st['hits'], b['hits'], b.get('force')):
            return self._json({
                'error': '人标击球从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['hits']), len(b['hits'])),
                'hits': len(st['hits']), 'incoming': len(b['hits'])
            }, 409)
        with STATE_LOCK:
            if 'time' in b:
                st['time'] = round(float(b['time']), 2)
            if 'viewStart' in b:
                st['viewStart'] = round(float(b['viewStart']), 2)
            if 'viewSpan' in b:
                st['viewSpan'] = round(float(b['viewSpan']), 2)
            if 'manual' in b:
                st['manual'] = b['manual']
            if 'hits' in b:
                st['hits'] = sorted(round(float(x), 2) for x in b['hits'])
            if 'neg_hits' in b:
                st['neg_hits'] = sorted(round(float(x), 2) for x in b['neg_hits'])
            # auto / detectedUntil 由检测作业维护，不接受前端回写，
            # 否则多个标签页会把旧结果覆盖回来
            st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save_state()
        return self._json({'ok': True})

    def api_detect_start(self, b):
        global JOB
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': '没有打开视频'}, 400)
        if JOB and not JOB._finished:
            return self._json({'error': '检测正在进行'}, 409)
        info = probe(path)
        start = float(b.get('from') or 0)
        start = max(0.0, min(start, max(0.0, info['duration'] - 1.0)))
        if info['duration'] - start < 1.0:
            return self._json({'error': '当前位置已接近片尾'}, 400)
        JOB = DetectJob(path, start, info['duration'])
        JOB.start()
        return self._json({'ok': True, 'start': start, 'end': info['duration']})

    def api_detect_status(self, q):
        if not JOB:
            return self._json(dict(running=False, exists=False, auto=[],
                                   hits=[], motion=[], n_hit=0, n_mot=0,
                                   progress=0, processed=0))
        a = int((q.get('after_seg') or ['0'])[0])
        h = int((q.get('after_hit') or ['0'])[0])
        m = int((q.get('after_mot') or ['0'])[0])
        out = JOB.status(a, h, m)
        out['exists'] = True
        path = CURRENT.get('path')
        if path:
            with STATE_LOCK:
                st = get_state(path)
                out['auto'] = [dict(g) for g in st['auto']]
                out['auto_hits'] = [list(x) for x in st['auto_hits']]
        else:
            out['auto'] = []
            out['auto_hits'] = []
        return self._json(out)

    def api_detect_pause(self, b):
        if not JOB:
            return self._json({'ok': False})
        JOB.pause = bool(b.get('paused'))
        return self._json({'ok': True, 'paused': JOB.pause})

    def api_detect_stop(self):
        if JOB:
            JOB.kill()
            JOB.pause = False
        return self._json({'ok': True})

    def api_clear_auto(self):
        """清除当前视频的机标结果（机标回合 + 机标击球 + 扫描进度），保留人标。"""
        global JOB
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': '没有打开视频'}, 400)
        # 检测线程退出时会做一次 final publish；等它写完再清，避免刚清完又被写回
        if JOB and not JOB._finished:
            JOB.kill()
            JOB.pause = False
            for _ in range(100):
                if JOB._finished:
                    break
                time.sleep(0.05)
        st = get_state(path)
        backup_state_file(force=True)
        with STATE_LOCK:
            st['auto'] = []
            st['auto_hits'] = []
            st['detectedUntil'] = 0.0
            st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save_state()
        return self._json({'ok': True, 'path': path})

    def api_manual(self, b):
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': 'no video'}, 400)
        st = get_state(path)
        if 'manual' in b and manual_drop_blocked(st['manual'], b['manual'], b.get('force')):
            return self._json({
                'error': '人标回合从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['manual']), len(b['manual'])),
                'manual': len(st['manual']), 'incoming': len(b['manual'])
            }, 409)
        if 'hits' in b and hits_drop_blocked(st['hits'], b['hits'], b.get('force')):
            return self._json({
                'error': '人标击球从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['hits']), len(b['hits'])),
                'hits': len(st['hits']), 'incoming': len(b['hits'])
            }, 409)
        with STATE_LOCK:
            st['manual'] = b.get('manual', st['manual'])
            if 'hits' in b:
                st['hits'] = sorted(round(float(x), 2) for x in b['hits'])
            if 'neg_hits' in b:
                st['neg_hits'] = sorted(round(float(x), 2) for x in b['neg_hits'])
        save_state()
        return self._json({'ok': True, 'count': len(st['manual']), 'hits': len(st['hits']),
                           'neg_hits': len(st['neg_hits'])})

    def api_export_manual(self):
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': 'no video'}, 400)
        st = get_state(path)
        os.makedirs(LABEL_DIR, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        ts = time.strftime('%Y%m%d_%H%M%S')
        out = os.path.join(LABEL_DIR, '%s_%s.csv' % (name, ts))
        dur = 0.0
        try:
            dur = probe(path)['duration']
        except Exception:
            pass
        lines = ['idx,start_s,end_s,duration_s,video_name,video_path,video_duration_s,exported_at']
        with STATE_LOCK:
            rows = list(st['manual'])
        for i, (a, e2) in enumerate(rows, 1):
            lines.append('%d,%.2f,%.2f,%.2f,%s,%s,%.2f,%s' % (
                i, a, e2, e2 - a, name, path.replace(',', ' '), dur,
                time.strftime('%Y-%m-%d %H:%M:%S')))
        data = '\ufeff' + '\r\n'.join(lines) + '\r\n'
        with open(out, 'w', encoding='utf-8') as f:
            f.write(data)
        body = data.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/csv; charset=utf-8')
        self.send_header('Content-Disposition',
                         'attachment; filename="%s_manual.csv"' % quote(name))
        self.send_header('X-Saved-Path', quote(out))
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def api_proxy_build(self):
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': 'no video'}, 400)
        if not PROXY['running']:
            build_proxy(path)
        return self._json({'ok': True})

    def api_clip(self, b):
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': 'no video'}, 400)
        a = float(b.get('start', 0))
        e2 = float(b.get('end', 0))
        if e2 - a < 0.3:
            return self._json({'error': '区间太短'}, 400)
        try:
            out, outdir = encode_clip(path, a, e2)
        except Exception as e:
            return self._json({'error': str(e)[:200]}, 500)
        return self._json({'ok': True, 'path': out, 'dir': outdir})

    def api_clip_start(self, b):
        """异步导出片段：先返回，前端轮询 /api/clip/status 拿进度"""
        path = CURRENT.get('path')
        if not path:
            return self._json({'error': 'no video'}, 400)
        a = float(b.get('start', 0))
        e2 = float(b.get('end', 0))
        if e2 - a < 0.3:
            return self._json({'error': '区间太短'}, 400)
        outdir, out = clip_path_of(path, a, e2)
        # 已导出且比源文件新：直接复用，秒出
        if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(path) \
                and os.path.getsize(out) > 20000:
            with CLIP_LOCK:
                CLIP.update(running=False, progress=1.0, path=out, error=None,
                            name=os.path.basename(out), key=None, cached=True)
            return self._json({'ok': True, 'cached': True, 'path': out, 'name': CLIP['name']})
        if CLIP['running']:
            return self._json({'error': '已有片段在导出，请稍候'}, 409)
        with CLIP_LOCK:
            CLIP.update(running=True, progress=0.0, path=None, error=None,
                        name=os.path.basename(out), cached=False)

        def work():
            try:
                encode_clip(path, a, e2)
                with CLIP_LOCK:
                    CLIP.update(running=False, progress=1.0, error=None)
            except Exception as e:
                with CLIP_LOCK:
                    CLIP.update(running=False, error=str(e)[:200], path=None)

        threading.Thread(target=work, daemon=True).start()
        return self._json({'ok': True, 'cached': False, 'name': os.path.basename(out)})

    def api_clipboard(self, b):
        """把文件放入 Windows 剪贴板（文件列表），可直接粘贴到微信等应用"""
        path = b.get('path') or ''
        paths = b.get('paths')
        if isinstance(paths, list) and paths:
            files = paths
        else:
            files = [path] if path else []
        if not files or not all(p and os.path.isfile(p) for p in files):
            return self._json({'error': '文件不存在'}, 400)
        ok, err = copy_file_to_clipboard(files)
        if ok:
            return self._json({'ok': True})
        return self._json({'error': err}, 500)

    def api_reveal(self, b):
        path = b.get('path') or ''
        try:
            if path and os.path.exists(path):
                subprocess.Popen(['explorer', '/select,', os.path.normpath(path)])
            elif b.get('dir'):
                subprocess.Popen(['explorer', os.path.normpath(b['dir'])])
        except Exception:
            pass
        return self._json({'ok': True})

    # ---- 文件响应（支持 Range） ----
    def serve_file(self, path, stream=False):
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
        if path.lower().endswith('.mp4'):
            ctype = 'video/mp4'
        elif path.lower().endswith('.csv'):
            ctype = 'text/csv; charset=utf-8'
        rng = self.headers.get('Range')
        m = re.match(r'bytes=(\d*)-(\d*)$', (rng or '').strip()) if rng else None
        if not m:
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(size))
            self.send_header('Accept-Ranges', 'bytes')
            self.end_headers()
            with open(path, 'rb') as f:
                shutil.copyfileobj(f, self.wfile, 262144)
            return
        start = int(m.group(1)) if m.group(1) else 0
        end = int(m.group(2)) if m.group(2) else size - 1
        if start >= size or end < start:
            self.send_response(416)
            self.send_header('Content-Range', 'bytes */%d' % size)
            self.end_headers()
            return
        end = min(end, size - 1)
        self.send_response(206)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(262144, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except Exception:
                    break
                left -= len(chunk)


# ---------------- 局域网访问（主机名 / 防火墙） ----------------

def host_name():
    """本机 NetBIOS 名（去掉 FQDN 后缀），局域网用它比 IP 稳"""
    try:
        n = socket.gethostname()
    except Exception:
        return ''
    return n.split('.')[0]


def lan_ips():
    """本机在局域网里的 IPv4，出口网卡优先；只作备用显示"""
    out = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.25)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith('127.'):
            out.append(ip)
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith('127.') and ip not in out:
                out.append(ip)
    except Exception:
        pass
    return out


def _fw_rule_name(port):
    return 'Badminton Rally Detect %d' % port


def is_local_addr(addr):
    """请求是否来自本机（回环，或本机任一网卡地址）"""
    if not addr:
        return False
    if addr.startswith('127.') or addr in ('::1', 'localhost'):
        return True
    try:
        return addr in lan_ips()
    except Exception:
        return False


def _fw_show(port):
    """规则是否存在。netsh show 在规则不存在时退出码不一定是 1，
    所以按输出里有没有我们的规则名判断（规则名是 ASCII，不受系统编码影响）。"""
    if os.name != 'nt':
        return False
    name = _fw_rule_name(port)
    try:
        r = subprocess.run(['netsh', 'advfirewall', 'firewall', 'show', 'rule',
                            'name=%s' % name],
                           capture_output=True, timeout=6)
        out = (r.stdout or b'') + (r.stderr or b'')
        return name.encode('ascii') in out
    except Exception:
        return False


def _fw_add(port):
    """放行入站 TCP。非管理员时通过 UAC 让 netsh 加规则。返回 True=已就绪。"""
    if os.name != 'nt':
        return True
    name = _fw_rule_name(port)
    args = ('advfirewall firewall add rule name="%s" dir=in action=allow '
            'protocol=TCP localport=%d' % (name, port))
    try:
        if ctypes.windll.shell32.IsUserAnAdmin() != 0:
            r = subprocess.run(['netsh', 'advfirewall', 'firewall', 'add', 'rule',
                                'name="%s"' % name, 'dir=in', 'action=allow',
                                'protocol=TCP', 'localport=%d' % port],
                               capture_output=True, timeout=8)
            return r.returncode == 0 or _fw_show(port)
    except Exception:
        pass
    try:
        rc = ctypes.windll.shell32.ShellExecuteW(None, 'runas', 'netsh.exe', args, None, 0)
        if rc <= 32:
            return False
        print('  已弹出 UAC 确认框，请点「是」以放行防火墙…')
        for _ in range(12):
            time.sleep(0.4)
            if _fw_show(port):
                return True
        return False
    except Exception as e:
        print('  防火墙规则添加失败：%s' % e)
        return False


def free_port(start=PORT_DEFAULT, tries=40):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST, p))
                return p
            except OSError:
                continue
    raise SystemExit('no free port')


class Server(ThreadingHTTPServer):
    allow_reuse_address = False


def already_running(port):
    try:
        import urllib.request
        with urllib.request.urlopen('http://%s:%d/api/state' % (LOOPBACK, port), timeout=1.2) as r:
            return b'"open"' in r.read(200)
    except Exception:
        return False


def main():
    global STATE
    STATE = load_state()
    no_fw = '--no-fw' in sys.argv
    if already_running(PORT_DEFAULT):
        url = 'http://%s:%d/' % (LOOPBACK, PORT_DEFAULT)
        print('服务已在运行，直接打开：%s' % url)
        webbrowser.open(url)
        return
    port = free_port()

    # ---- 防火墙：只在规则不存在时加一次，之后启动零打扰 ----
    if not no_fw:
        if _fw_show(port):
            print('防火墙：入站 TCP %d 已放行（规则「%s」）' % (port, _fw_rule_name(port)))
        elif _fw_add(port):
            print('防火墙：已放行入站 TCP %d（规则「%s」）' % (port, _fw_rule_name(port)))
        else:
            print('防火墙：未能自动放行 —— 局域网设备可能连不上。')
            print('        可手动在「Windows Defender 防火墙 → 允许应用通过防火墙」里放行 Python，')
            print('        或以管理员身份执行：')
            print('        netsh advfirewall firewall add rule name="%s" dir=in action=allow '
                  'protocol=TCP localport=%d' % (_fw_rule_name(port), port))

    httpd = Server((HOST, port), Handler)
    name = host_name()
    ips = lan_ips()
    print('')
    print('羽毛球视频回合自动检测 —— 服务已启动')
    print('  本机：    http://%s:%d/' % (LOOPBACK, port))
    if name:
        print('  局域网：  http://%s:%d/' % (name, port))
        if ips:
            print('            备用：http://%s:%d/' % (ips[0], port))
    elif ips:
        print('  局域网：  http://%s:%d/' % (ips[0], port))
    print('')
    print('关闭本窗口即停止服务。状态保存在 %s' % STATE_FILE)
    threading.Timer(0.7, lambda: webbrowser.open('http://%s:%d/' % (LOOPBACK, port))).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if JOB:
                JOB.kill()
        except Exception:
            pass
        httpd.server_close()


if __name__ == '__main__':
    main()
