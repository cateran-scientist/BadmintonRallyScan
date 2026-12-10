# 只读验证：在隔离端口（8862）上起一个 app_server 副本，验证新的
# /api/pose_tracks/dump 落盘接口；用 _t_dump_client.js 发真实载荷。
# 不碰 8766，不碰真实 app_state.json。跑完自己清理。
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path('P:/tracknet')
PORT = 8862
TEST_STATE = ROOT / 'app_state.test.json'

# 端口必须空闲
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    if s.connect_ex(('127.0.0.1', PORT)) == 0:
        raise SystemExit('端口 %d 已被占用，换一个' % PORT)

shutil.copyfile(ROOT / 'app_state.json', TEST_STATE)

sys.path.insert(0, str(ROOT))
import app_server

app_server.STATE_FILE = str(TEST_STATE)          # 隔离状态文件
app_server.STATE = app_server.load_state()

httpd = app_server.Server(('127.0.0.1', PORT), app_server.Handler)
th = threading.Thread(target=httpd.serve_forever, daemon=True)
th.start()
print('隔离服务已起：127.0.0.1:%d' % PORT)

ok = True
try:
    # 1) 静态页仍能取到，且与磁盘一致（防并行会话覆盖）
    with urllib.request.urlopen('http://127.0.0.1:%d/' % PORT, timeout=5) as r:
        page = r.read()
    disk = (ROOT / 'index.html').read_bytes()
    same = page == disk
    print('GET / 与磁盘 index.html 一致：%s（%d 字节）' % (same, len(page)))
    ok &= same

    # 2) 真实载荷落盘
    for var in ('ylp640_256', 'ylp640_320'):
        p = subprocess.run(['node', str(ROOT / '_t_dump_client.js'),
                            'http://127.0.0.1:%d/api/pose_tracks/dump' % PORT, var],
                           capture_output=True, text=True, cwd=str(ROOT), timeout=600)
        line = (p.stdout or '').strip().splitlines()[-1] if p.stdout.strip() else ''
        print('%s → %s' % (var, line or ('无输出 stderr=' + (p.stderr or '')[:200])))
        if not line.startswith('RESP '):
            ok = False
            continue
        j = json.loads(line[5:])
        if not j.get('ok'):
            ok = False
            continue
        f = Path(j['file'])
        d = json.loads(f.read_text(encoding='utf-8'))
        ids = sorted({e['id'] for row in d['rows'] for e in row['dets']})
        # 抽查一个检测：字段齐不齐
        e = d['rows'][0]['dets'][0] if d['rows'][0]['dets'] else None
        print('   落盘 %s：%.1f MB，%d 帧 / %d 检测 / %d 追踪号（#%d ~ #%d）'
              % (f.name, f.stat().st_size / 1e6, d['n_frames'], d['n_det'],
                 d['n_ids'], ids[0], ids[-1]))
        print('   首帧 t=%.3f，字段：%s；kpts 长度 %s；foot 行数 %d'
              % (d['rows'][0]['t'], sorted(e.keys()) if e else None,
                 len(e['kpts']) if e and e.get('kpts') else None, len(d['foot'])))
        # 抽查 353/354 那例是否在（ylp640_256，t≈11.767/11.800）
        for tt in (11.767, 11.800):
            row = next((r for r in d['rows'] if abs(r['t'] - tt) < 1e-6), None)
            if row:
                print('   t=%.3f 的追踪号：%s' % (tt, [x['id'] for x in row['dets']]))
        f.unlink()          # 测试产物，不留在 sig/
        print('   已删除测试产物')

    # 3) 变体名不合法必须被拒（防路径穿越）
    req = urllib.request.Request(
        'http://127.0.0.1:%d/api/pose_tracks/dump' % PORT,
        data=json.dumps({'variant': '../../evil', 'rows': [{'t': 0, 'dets': []}]}).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=5) as r:
        j = json.loads(r.read())
    print('非法变体名被拒：%s（%s）' % (not j.get('ok'), j.get('error')))
    ok &= (not j.get('ok'))
    print('sig 目录里有没有漏网的 pose_tracks_*：%s'
          % [p.name for p in (ROOT / 'sig').glob('pose_tracks_*')])
finally:
    httpd.shutdown()
    httpd.server_close()
    try:
        TEST_STATE.unlink()
    except OSError:
        pass
    print('隔离服务已停，测试状态文件已删')

print('结论：%s' % ('全部通过' if ok else '★ 有失败项'))
