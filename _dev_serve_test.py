# -*- coding: utf-8 -*-
"""测试用启动器：独立端口 + 独立状态文件，绝不碰真实的 app_state.json。

用法：PORT=8830 venv/Scripts/python.exe _dev_serve_test.py
"""
import os
import shutil
import sys

sys.argv.append('--no-fw')          # 测试端口不往防火墙里塞规则

import app_server

ROOT = os.path.dirname(os.path.abspath(__file__))
TEST_STATE = os.path.join(ROOT, 'app_state.test.json')
if not os.path.exists(TEST_STATE):
    shutil.copy2(os.path.join(ROOT, 'app_state.json'), TEST_STATE)

app_server.STATE_FILE = TEST_STATE          # main() 里才 load_state()，这里改来得及
_port = int(os.environ.get('PORT', '8830') or 8830)
app_server.PORT_DEFAULT = _port
app_server.free_port.__defaults__ = (_port, 40)

app_server.main()
