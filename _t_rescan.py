# -*- coding: utf-8 -*-
"""用当前代码把 annot.mp4 全片重扫一遍，写回 app_state.json（只动机标三个字段）。

★ 陷阱：app_server 的 STATE 只在 main() 里 load_state()，脚本 import 之后 STATE 是空的，
  直接 save_state() 会把整个状态文件洗空（连人标一起丢）。必须先手动 load。
用法: venv/Scripts/python.exe _t_rescan.py
"""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_server

ROOT = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(ROOT, 'annot.mp4')
DUR = 600.63

# ---- 关键：先把状态读进内存，否则 save_state() 会洗空整个文件 ----
app_server.STATE = app_server.load_state()
KEY = app_server.key_of(PATH)
print('状态里有 %d 个视频，annot 的 key = %r' % (len(app_server.STATE), KEY))
for k, v in app_server.STATE.items():
    if isinstance(v, dict):
        print('   %-42s hits %3d  manual %3d  landings %3d  auto %3d  auto_hits %4d'
              % (k[-42:], len(v.get('hits') or []), len(v.get('manual') or []),
                 len(v.get('landings') or []), len(v.get('auto') or []),
                 len(v.get('auto_hits') or [])))
assert KEY in app_server.STATE, 'annot 的 key 不在状态里，中止（别洗空文件）'
st = app_server.STATE[KEY]
n_hits, n_manual, n_land = len(st.get('hits') or []), len(st.get('manual') or []), len(st.get('landings') or [])
assert n_hits > 0 and n_manual > 0, '人标为空，中止！'

st['auto'] = []
st['auto_hits'] = []
st['coverage'] = []
st['detectedUntil'] = 0
app_server.save_state()
# 立刻回读确认：人标还在，其它视频还在
chk = json.load(open(app_server.STATE_FILE, encoding='utf-8'))
kv = chk[KEY]
assert len(chk) == len(app_server.STATE), '视频数量变了，中止！'
assert len(kv.get('hits') or []) == n_hits, '人标丢了，中止！'
assert len(kv.get('manual') or []) == n_manual, '回合标注丢了，中止！'
assert len(kv.get('landings') or []) == n_land, '球落标注丢了，中止！'
print('已清空机标并回读确认：人标 hits %d / manual %d / landings %d 完好，视频 %d 个'
      % (n_hits, n_manual, n_land, len(chk)))

t0 = time.time()
job = app_server.start_gap_job(PATH, DUR, (0.0, DUR), 0.0, foreground=True)
if not job:
    print('起不了作业'); sys.exit(1)
job.join(1200)          # start_gap_job 内部已经 start() 了
app_server.save_state()
print('扫完用时 %.1fs  error=%s' % (time.time() - t0, getattr(job, 'error', None)))

chk = json.load(open(app_server.STATE_FILE, encoding='utf-8'))
kv = chk[KEY]
print('扫后：auto %d 段  auto_hits %d 拍  coverage %s  detectedUntil %.1f'
      % (len(kv.get('auto') or []), len(kv.get('auto_hits') or []),
         kv.get('coverage'), kv.get('detectedUntil') or 0))
print('人标复查：hits %d / manual %d / landings %d'
      % (len(kv.get('hits') or []), len(kv.get('manual') or []), len(kv.get('landings') or [])))
