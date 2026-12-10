"""验证：删第一轨后，第二轨的 3 条场地标定全部保留（机标只认第一条）。"""
import json, os, sys, urllib.parse, urllib.request

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8874
BASE = 'http://127.0.0.1:%d' % PORT
A = os.path.abspath('clip10m.mp4')
Bv = os.path.abspath('pilot3min.mp4')


def call(path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode('utf-8'))


def npx(c):
    return (c or {}).get('court', {}).get('net_px')


ok, bad = [], []


def chk(cond, msg):
    (ok if cond else bad).append(msg)


st0 = call('/api/state?path=' + urllib.parse.quote(A))
print('BEFORE tracks', [(t['name'], [npx(c) for c in t['courts']]) for t in st0['tracks']])
chk(len(st0['tracks']) == 2, '打开项目后 2 条轨道')
chk([npx(c) for c in st0['tracks'][1]['courts']] == [101, 102, 103],
    '副轨 3 条标定原样读回（101/102/103）')

j = call('/api/track/remove', {'path': A, 'i': 0})
print('REMOVE ok=%s path=%s' % (j.get('ok'), j.get('path')))
chk(os.path.normcase(j.get('path', '')) == os.path.normcase(Bv), '/api/track/remove 返回新主视频路径')
trs = (j.get('state') or {}).get('tracks') or []
chk(len(trs) == 1, '返回的轨道表只剩 1 条')
courts = (trs[0].get('courts') if trs else []) or []
print('AFTER payload courts', [(c['t'], npx(c)) for c in courts])
chk([c['t'] for c in courts] == [0.0, 60.0, 120.0], 'payload 里 3 条标定时间都在（0/60/120）')
chk([npx(c) for c in courts] == [101, 102, 103], 'payload 里 3 条标定内容没变')
chk(npx({'court': (j.get('state') or {}).get('court')}) == 101, 'payload state.court（机标用）是最早那条 101')

# 重新读 state（模拟刷新页面）不能再被截断
st1 = call('/api/state?path=' + urllib.parse.quote(Bv))
print('AFTER state courts', [(c['t'], npx(c)) for c in st1['tracks'][0]['courts']])
chk([npx(c) for c in st1['tracks'][0]['courts']] == [101, 102, 103], 'GET /api/state 回读仍是 3 条')
chk(npx({'court': st1.get('court')}) == 101, 'GET /api/state 的 court 仍是 101')

# 前端整表回写（tracksPayload）也不能被截断
body = {'path': Bv, 'court': st1['court'], 'tracks': st1['tracks']}
call('/api/state', body)
st2 = call('/api/state?path=' + urllib.parse.quote(Bv))
chk([npx(c) for c in st2['tracks'][0]['courts']] == [101, 102, 103],
    '前端 POST /api/state 整表回写后仍是 3 条（不再截断）')

# 项目文件
pj = json.load(open('_t_proj_court.tnproj.json', encoding='utf-8'))
chk(os.path.normcase(pj['main']) == os.path.normcase(Bv), '项目文件 main 已改成 pilot3min')
pcourts = (pj.get('tracks') or [{}])[0].get('courts') or []
print('PROJ courts', [(c['t'], npx(c)) for c in pcourts])
chk(len(pcourts) >= 3, '项目文件 tracks[0] 里标定没被删（≥3，实际 %d）' % len(pcourts))

# 原视频自己的状态：机标留守 + 自己那条标定还在
sta = call('/api/state?path=' + urllib.parse.quote(A))
print('OLD VIDEO', len(sta['tracks']), len(sta['auto_hits']), [npx(c) for c in sta['tracks'][0]['courts']])
chk(len(sta['tracks']) == 1 and npx(sta['tracks'][0]['courts'][0]) == 150,
    '原主视频退成普通轨道，自己的标定 150 还在')
chk(len(sta['auto_hits']) == 2, '原主视频的机标留守（2 个自动击球）')

# 前端整表回写用的是 camelCase（court.netPx）：服务端要认这个键，否则刷新一次网高像素就丢
fe = []
for c in st2['tracks'][0]['courts']:
    fe.append({'t': c['t'], 'court': {'lines': c['court']['lines'], 'netPx': 111}})
call('/api/state', {'path': Bv, 'tracks': [dict(st2['tracks'][0], courts=fe)]})
st3 = call('/api/state?path=' + urllib.parse.quote(Bv))
print('NETPX round-trip', [npx(c) for c in st3['tracks'][0]['courts']])
chk([npx(c) for c in st3['tracks'][0]['courts']] == [111, 111, 111],
    '前端 netPx 键回写后服务端存成 net_px（不再丢网高像素）')

print('PASS %d / FAIL %d' % (len(ok), len(bad)))
for m in ok:
    print('  ok ', m)
for m in bad:
    print('  FAIL', m)
sys.exit(1 if bad else 0)
