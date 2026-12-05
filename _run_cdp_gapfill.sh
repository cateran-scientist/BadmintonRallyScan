#!/bin/sh
# 隔离端口 8848 + 隔离状态文件，跑 CDP 端到端测试
PORT=8848 venv/Scripts/python.exe _dev_serve_gap.py > /tmp/cdp_gap_server.log 2>&1 &
SRV=$!
sleep 3
node cdp_gapfill.js
RC=$?
kill $SRV 2>/dev/null
sleep 1
exit $RC
