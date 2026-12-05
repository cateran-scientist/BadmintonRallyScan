#!/bin/sh
PORT=8848 venv/Scripts/python.exe _dev_serve_gap.py > /tmp/nohijack_server.log 2>&1 &
SRV=$!
sleep 4
node cdp_nohijack.js
RC=$?
kill $SRV 2>/dev/null
sleep 1
exit $RC
