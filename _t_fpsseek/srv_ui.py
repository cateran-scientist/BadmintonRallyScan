"""一次性 UI 冒烟测试服务器：把**真的** index.html 起来，但把 /api/* 全部伪造，
视频仍用真的 annot.mp4。这样能验证前端交互（速度档、方向键步长），
又完全不碰 8766 的状态文件。用完即杀。"""
import os, re, json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.abspath(os.path.join(ROOT, '..', 'index.html'))
VIDEO = os.path.abspath(os.path.join(ROOT, '..', 'annot.mp4'))

STATE = {
    "open": True, "path": "P:\\tracknet\\annot.mp4", "name": "annot.mp4",
    "time": 100.0, "viewStart": 0.0, "viewSpan": 600.633, "manual": [], "auto": [],
    "detectedUntil": 0, "hits": [], "neg_hits": [], "auto_hits": [], "landings": [],
    "auto_lands": [], "shoe_cont": [], "shoe_burst": [], "footstep": [],
    "auto_shoe_cont": [], "auto_shoe_burst": [], "auto_footstep": [],
    "vhit_manual": [], "hits_audible": [], "man_events": [], "coverage": [],
    "coverage_motion": [], "coverage_seg": [], "court": None,
}
OPEN = {
    "cancelled": False, "path": "P:\\tracknet\\annot.mp4", "name": "annot.mp4",
    "token": "x", "playable": True, "proxyToken": None, "gaps": [], "covered": 0,
    "video": {"duration": 600.633, "vcodec": "h264", "width": 1920, "height": 1080,
              "fps": 30.0, "has_audio": True, "acodec": "aac", "profile": "High",
              "level": 40, "tag": "avc1", "codec_str": ""},
    "state": dict(STATE),
}


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _send(self, body, ctype='application/json; charset=utf-8', code=200):
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _api(self):
        p = self.path.split('?')[0]
        if p == '/api/state':
            self._send(json.dumps(STATE).encode())
        elif p == '/api/open':
            self._send(json.dumps(OPEN).encode())
        elif p == '/api/detect/status':
            self._send(b'{"exists": false}')
        else:
            self._send(b'{}')

    def do_POST(self):
        n = int(self.headers.get('Content-Length') or 0)
        if n:
            try:
                self.rfile.read(n)
            except Exception:
                pass
        if self.path.startswith('/api/'):
            self._api()
        else:
            self.send_error(404)

    def do_GET(self):
        p = self.path.split('?')[0]
        if p in ('/', '/index.html'):
            body = open(PAGE, 'rb').read()
            self._send(body, 'text/html; charset=utf-8')
            return
        if p == '/video':
            self._range(VIDEO)
            return
        if p.startswith('/api/'):
            self._api()
            return
        self._send(b'{}')

    def _range(self, path):
        size = os.path.getsize(path)
        rng = self.headers.get('Range')
        m = re.match(r'bytes=(\d*)-(\d*)$', (rng or '').strip()) if rng else None
        if not m:
            self.send_response(200)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Content-Length', str(size))
            self.send_header('Accept-Ranges', 'bytes')
            self.end_headers()
            with open(path, 'rb') as f:
                while True:
                    c = f.read(262144)
                    if not c:
                        break
                    self.wfile.write(c)
            return
        start = int(m.group(1)) if m.group(1) else 0
        end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
        self.send_response(206)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                c = f.read(min(262144, left))
                if not c:
                    break
                try:
                    self.wfile.write(c)
                except Exception:
                    break
                left -= len(c)


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8898
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
