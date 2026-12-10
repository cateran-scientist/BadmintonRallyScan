"""一次性测试服务器：只给 _t_fpsseek 的测量页提供 annot.mp4（支持 Range + CORS）。
不碰 8766，不读写 app_state.json。用完即杀。"""
import os, re, sys, mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.abspath(os.path.join(ROOT, '..', 'annot.mp4'))


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'Range')

    def do_GET(self):
        p = self.path.split('?')[0]
        if p in ('/', '/t.html'):
            body = open(os.path.join(ROOT, 't.html'), 'rb').read()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self._cors()
            self.end_headers()
            self.wfile.write(body)
            return
        if p == '/v.mp4':
            self._video()
            return
        self.send_error(404)

    def _video(self):
        size = os.path.getsize(VIDEO)
        rng = self.headers.get('Range')
        m = re.match(r'bytes=(\d*)-(\d*)$', (rng or '').strip()) if rng else None
        if not m:
            self.send_response(200)
            self.send_header('Content-Type', 'video/mp4')
            self.send_header('Content-Length', str(size))
            self.send_header('Accept-Ranges', 'bytes')
            self._cors()
            self.end_headers()
            with open(VIDEO, 'rb') as f:
                while True:
                    c = f.read(262144)
                    if not c:
                        break
                    self.wfile.write(c)
            return
        start = int(m.group(1)) if m.group(1) else 0
        end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1)
        self.send_response(206)
        self.send_header('Content-Type', 'video/mp4')
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self._cors()
        self.end_headers()
        with open(VIDEO, 'rb') as f:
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
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8899
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
