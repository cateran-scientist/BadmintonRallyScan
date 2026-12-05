# -*- coding: utf-8 -*-
"""缺口调度测试用启动器：独立端口 + 独立状态文件 + 独立备份目录。

绝不碰真实的 app_state.json / state_backups/。
用法：PORT=8832 venv/Scripts/python.exe _dev_serve_gap.py
"""
import os
import shutil
import sys
import tempfile
import webbrowser

webbrowser.open = lambda *a, **k: False
sys.argv.append('--no-fw')          # 测试端口不往防火墙里塞规则

import app_server

ROOT = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(tempfile.gettempdir(), 'tracknet_gaptest')
os.makedirs(TMP, exist_ok=True)
TEST_STATE = os.path.join(TMP, 'app_state.json')
if not os.path.exists(TEST_STATE):
    shutil.copy2(os.path.join(ROOT, 'app_state.json'), TEST_STATE)

app_server.STATE_FILE = TEST_STATE
app_server.STATE_BACKUP_DIR = os.path.join(TMP, 'backups')
_port = int(os.environ.get('PORT', '8832') or 8832)
app_server.PORT_DEFAULT = _port
app_server.free_port.__defaults__ = (_port, 40)

app_server.main()
