# -*- coding: utf-8 -*-
"""隔离服务：独立端口 + 独立状态副本，用来验证「第一轨小喇叭 / 勾选框」两处修复。
用法：venv/Scripts/python.exe _t_serve_mute.py
"""
import os
import shutil
import sys

sys.argv.append('--no-fw')

import app_server

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_STATE = os.path.join(ROOT, 'app_state.test.mute.json')
if not os.path.exists(TEST_STATE):
    shutil.copy2(os.path.join(ROOT, 'app_state.test.json'), TEST_STATE)

app_server.STATE_FILE = TEST_STATE
_port = int(os.environ.get('PORT', '8874') or 8874)
app_server.PORT_DEFAULT = _port
app_server.free_port.__defaults__ = (_port, 40)

app_server.main()
