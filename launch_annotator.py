# -*- coding: utf-8 -*-
"""羽毛球回合手工标注器 —— 本地启动器

启动一个支持 HTTP Range 的本地静态服务（视频拖动/跳转需要），
然后在默认浏览器打开标注页面。

用法：双击 run_annotator.bat，或  python launch_annotator.py
"""
import os
import re
import socket
import sys
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
PAGE = "/index.html"
HOST = "127.0.0.1"


class RangeHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().do_GET()
        if not os.path.isfile(path):
            self.send_error(404, "File not found")
            return

        size = os.path.getsize(path)
        ctype = self.guess_type(path)
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)$", (rng or "").strip()) if rng else None

        if not m:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            with open(path, "rb") as f:
                self.copyfile(f, self.wfile)
            return

        start = int(m.group(1)) if m.group(1) else 0
        end = int(m.group(2)) if m.group(2) else size - 1
        if start >= size or end < start:
            self.send_response(416)
            self.send_header("Content-Range", "bytes */%d" % size)
            self.end_headers()
            return
        end = min(end, size - 1)
        length = end - start + 1

        self.send_response(206)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Range", "bytes %d-%d/%d" % (start, end, size))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                    break
                remaining -= len(chunk)


def free_port(start=8765, tries=60):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST, p))
                return p
            except OSError:
                continue
    raise SystemExit("找不到可用端口")


def already_running(port):
    """端口上是否已经是本标注器（用于复用同一 origin，保住 localStorage 里的标注）。"""
    try:
        import urllib.request
        with urllib.request.urlopen("http://%s:%d%s" % (HOST, port, PAGE), timeout=1.5) as r:
            return "羽毛球回合手工标注" in r.read(4096).decode("utf-8", "ignore")
    except Exception:
        return False


def main():
    if not os.path.exists(os.path.join(ROOT, "annot.mp4")):
        print("!! 未找到 annot.mp4，请先放在 %s 下" % ROOT)
        try:
            input("按回车退出...")
        except EOFError:
            pass
        return

    port = 8765
    if already_running(port):
        url = "http://%s:%d%s" % (HOST, port, PAGE)
        print("标注器已在运行，直接打开：%s" % url)
        webbrowser.open(url)
        try:
            input("按回车关闭本窗口（不影响已运行的标注器）...")
        except EOFError:
            pass
        return

    try:
        httpd = ThreadingHTTPServer((HOST, port), RangeHandler)
    except OSError:
        port = free_port(port + 1)
        httpd = ThreadingHTTPServer((HOST, port), RangeHandler)
        print("!! 端口 8765 被其他程序占用，改用 %d（与之前的标注记录不互通）" % port)

    url = "http://%s:%d%s" % (HOST, port, PAGE)
    print("标注器已启动：%s" % url)
    print("标注结果会自动保存在浏览器本地；结束时点右侧「导出 CSV」保存到文件。")
    print("关闭本窗口即停止服务。")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
