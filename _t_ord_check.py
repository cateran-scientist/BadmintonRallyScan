# 服务端「调整轨道顺序」验证：POST /api/track/reorder
# 用法：python _t_ord_check.py 8877
import json, os, sys, urllib.request, urllib.parse

PORT = sys.argv[1] if len(sys.argv) > 1 else '8877'
BASE = 'http://127.0.0.1:%s' % PORT
A = os.path.abspath('clip10m.mp4')
B = os.path.abspath('pilot3min.mp4')
C = os.path.abspath('pilot3min_b.mp4')

ok = [0]; bad = []


def chk(cond, msg):
    if cond:
        ok[0] += 1
        print('  OK  ' + msg)
    else:
        bad.append(msg)
        print('  ** FAIL ' + msg)


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode()), r.status
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode()), e.code


def state_of(p):
    j, _ = call('/api/state?path=' + urllib.parse.quote(p))
    return j.get('state', j)


def names(st):
    return [os.path.basename(t['path']) for t in (st.get('tracks') or [])]


def npx(c):
    cc = (c or {}).get('court') or {}
    return int(cc.get('net_px') or cc.get('netPx') or 0)


# --- 1. 现场核对 ---
st0 = state_of(A)
chk(names(st0) == ['clip10m.mp4', 'pilot3min.mp4', 'pilot3min_b.mp4'], '初始三轨顺序 A,B,C')
chk(len(st0['tracks'][1]['courts']) == 3, '初始 B 有 3 条标定')

# --- 2. 非法 order ---
j, code = call('/api/track/reorder', {'path': A, 'order': [0, 0, 1]})
chk(code == 400 and not j.get('ok'), '重复下标的 order → 400 拒绝')
j, code = call('/api/track/reorder', {'path': A, 'order': [0, 1]})
chk(code == 400, '长度不对的 order → 400 拒绝')

# --- 3. 原顺序 → 不变 ---
j, code = call('/api/track/reorder', {'path': A, 'order': [0, 1, 2]})
chk(code == 200 and j.get('changed') is False, '原顺序 → changed=False，什么也不动')

# --- 4. 副轨互换（主视频不变）---
j, code = call('/api/track/reorder', {'path': A, 'order': [0, 2, 1]})
chk(code == 200 and j.get('changed') and j.get('main') == A, '副轨互换：主视频仍是 A')
st = state_of(A)
chk(names(st) == ['clip10m.mp4', 'pilot3min_b.mp4', 'pilot3min.mp4'], '副轨互换后顺序 A,C,B')
chk(len(st['tracks'][2]['courts']) == 3, 'B 的 3 条标定跟着 B 走')

# 换回来（当前 A,C,B → A,B,C：新顺序里 B 是旧下标 2）
j, code = call('/api/track/reorder', {'path': A, 'order': [0, 2, 1]})
st = state_of(A)
chk(names(st) == ['clip10m.mp4', 'pilot3min.mp4', 'pilot3min_b.mp4'], '换回原顺序 A,B,C')

# --- 5. 主视频换人：把 B 拖到第 1 位 ---
j, code = call('/api/track/reorder', {'path': A, 'order': [1, 0, 2]})
chk(code == 200 and os.path.normcase(j.get('path', '')) == os.path.normcase(B),
    '返回的 path / name 是 B（新的主视频）')
chk(j.get('name') == 'pilot3min.mp4', '返回的 name = pilot3min.mp4')
jst = j.get('state') or {}
chk(names(jst) == ['pilot3min.mp4', 'clip10m.mp4', 'pilot3min_b.mp4'],
    'payload 里轨道表顺序 B,A,C（A 没被删，变成普通轨道）')
chk([npx(c) for c in jst['tracks'][0]['courts']] == [101, 102, 103],
    'payload 里 B 的 3 条标定全部保留（101/102/103）')
chk(npx({'court': jst.get('court')}) == 101, 'payload 的 court（机标用）= 101，最早那条')
chk('court' not in j, '顶层没有 court 字段（和 /api/open 一致，单应只在 state 里）')
chk(jst.get('manual') == [[10.0, 20.0], [30.0, 40.0]], '人标回合原样搬过来')
chk(jst.get('hits') == [12.0, 35.0], '人标击球原样搬过来')
chk(jst.get('landings') == [18.0] and jst.get('neg_hits') == [15.0], '球落 / 负样本原样')
chk(jst.get('man_events') == [{'t': 11.0, 'type': 'serve'}], '人标事件原样')
chk(jst.get('shoe_cont') == [13.0] and jst.get('footstep') == [14.0], '脚步 / 鞋声原样')
chk(jst.get('vhit_manual') == [12.3], '击球画人标原样')
chk(jst.get('hits_audible') == [12.5], '可闻击球原样')
chk(not (jst.get('auto_hits') or []), '新主视频的机标是空的（从头扫）')
chk(not (jst.get('coverage') or []), '新主视频的覆盖账本也是空的')
chk(j.get('align_offset') == 2.0, '两轨起点差 2.0 s 如实回报（7 - 5）')
chk(j.get('moved') == 'clip10m.mp4', 'moved 写明被让位的是 clip10m.mp4')

# 状态文件与项目文件
stB = state_of(B)
chk(names(stB) == ['pilot3min.mp4', 'clip10m.mp4', 'pilot3min_b.mp4'], 'B 的状态条目里轨道表顺序 B,A,C')
stA = state_of(A)
chk(names(stA) == ['clip10m.mp4'], 'A 自己的状态条目收缩成只剩自己')
chk(len(stA.get('auto_hits') or []) == 2, 'A 的机标留守（2 个自动击球）')
chk(stA.get('detectedUntil') == 120.0, 'A 的扫描进度留守')
chk([npx(c) for c in stA['tracks'][0]['courts']] == [150], 'A 自己的标定 150 留守')

proj = json.load(open('_t_proj_ord.tnproj.json', encoding='utf-8'))
chk(os.path.normcase(proj['main']) == os.path.normcase(B), '项目文件 main 改成 B')
chk([os.path.basename(t['path']) for t in proj['tracks']] ==
    ['pilot3min.mp4', 'clip10m.mp4', 'pilot3min_b.mp4'], '项目文件 tracks 顺序 B,A,C')
pi, _ = call('/api/project')
chk(os.path.normcase(pi.get('main') or '') == os.path.normcase(B), '/api/project 的 main 也是 B')

# --- 6. 再把 A 抢回第一位（反向）---
j, code = call('/api/track/reorder', {'path': B, 'order': [1, 0, 2]})
chk(code == 200 and os.path.normcase(j.get('path', '')) == os.path.normcase(A),
    '反向：A 回到第 1 位，主视频变回 A')
jst = j.get('state') or {}
chk(names(jst) == ['clip10m.mp4', 'pilot3min.mp4', 'pilot3min_b.mp4'], '轨道表回到 A,B,C')
chk(len(jst.get('auto_hits') or []) == 2, 'A 的机标回来了（它自己的账本还在）')
chk([npx(c) for c in jst['tracks'][1]['courts']] == [101, 102, 103], 'B 的 3 条标定还在原处')
chk(npx({'court': jst.get('court')}) == 150, '机标单应回到 A 的 150')

# --- 7. 旧版提示（不可用时的非法路径）---
j, code = call('/api/track/reorder', {'path': A, 'order': []})
chk(code == 400 and j.get('error'), '空 order → 400 带原因')

print('\nPASS %d, FAIL %d' % (ok[0], len(bad)))
for b in bad:
    print('  FAILED:', b)
sys.exit(1 if bad else 0)
