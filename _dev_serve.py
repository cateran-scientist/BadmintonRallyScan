# -*- coding: utf-8 -*-
"""开发用启动器：不开浏览器窗口，可用 PORT 指定端口（方便和正在使用的实例隔离）。"""
import os
import sys
import webbrowser

webbrowser.open = lambda *a, **k: False
sys.argv.append('--no-fw')          # 开发端口不往防火墙里塞规则

import app_server

_port = int(os.environ.get('PORT', '0') or 0)
if _port:
    app_server.PORT_DEFAULT = _port
    app_server.free_port.__defaults__ = (_port, 40)

app_server.main()
