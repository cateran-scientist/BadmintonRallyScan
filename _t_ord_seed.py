# 造三轨隔离现场：A=主视频(clip10m，1 条标定 150) B/C=副轨（B 有 3 条标定 101/102/103，C 1 条 77）
# 用法：python _t_ord_seed.py [项目文件] [状态文件]
import json, os, sys

A = os.path.abspath('clip10m.mp4')
B = os.path.abspath('pilot3min.mp4')
C = os.path.abspath('pilot3min_b.mp4')
proj_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '_t_proj_ord.tnproj.json')
state_path = sys.argv[2] if len(sys.argv) > 2 else '_t_state_ord.json'

DEFAULT = [
    {'p1': [0.108, 0.675], 'p2': [0.905, 0.765], 'type': 'net'},
    {'p1': [0.108, 0.495], 'p2': [0.905, 0.585], 'type': 'net_band'},
    {'p1': [0.108, 0.675], 'p2': [0.108, 0.495], 'type': 'post_l'},
    {'p1': [0.905, 0.765], 'p2': [0.905, 0.585], 'type': 'post_r'},
    {'p1': [0.550, 1.000], 'p2': [0.000, 0.600], 'type': 'left'},
    {'p1': [1.000, 0.930], 'p2': [0.735, 0.470], 'type': 'right'},
    {'p1': [0.550, 1.000], 'p2': [1.000, 0.930], 'type': 'near'},
    {'p1': [0.000, 0.600], 'p2': [0.735, 0.470], 'type': 'far'},
]


def court(net_px, dx):
    return {'net_px': net_px,
            'lines': [{'p1': [round(min(1, max(0, p['p1'][0] + dx)), 3), p['p1'][1]],
                       'p2': [round(min(1, max(0, p['p2'][0] + dx)), 3), p['p2'][1]],
                       'type': p['type']} for p in DEFAULT]}


tracks = [
    dict(path=A, name='clip10m.mp4', offset=5.0, on=True, muted=False, aud=True,
         dur=600.611, w=1280, h=720,
         courts=[{'t': 0.0, 'court': court(150, 0.0)}]),
    dict(path=B, name='pilot3min.mp4', offset=7.0, on=True, muted=True, aud=True,
         dur=183.0, w=1920, h=1080,
         courts=[{'t': 0.0, 'court': court(101, 0.01)},
                 {'t': 60.0, 'court': court(102, 0.02)},
                 {'t': 120.0, 'court': court(103, 0.03)}]),
    dict(path=C, name='pilot3min_b.mp4', offset=9.0, on=True, muted=True, aud=True,
         dur=183.0, w=1920, h=1080,
         courts=[{'t': 0.0, 'court': court(77, 0.04)}]),
]
annot = {
    'time': 42.5, 'viewStart': 3.0, 'viewSpan': 120.0,
    'manual': [[10.0, 20.0], [30.0, 40.0]],
    'hits': [12.0, 35.0], 'neg_hits': [15.0], 'hits_audible': [12.5],
    'landings': [18.0], 'man_events': [{'t': 11.0, 'type': 'serve'}],
    'shoe_cont': [13.0], 'shoe_burst': [13.5], 'footstep': [14.0],
    'vhit_manual': [12.3],
    'auto': [{'start': 8.0, 'end': 21.0, 'duration': 13.0}],
    'auto_hits': [[12.1, 0.91], [35.2, 0.77]], 'auto_lands': [17.8],
    'auto_shoe_cont': [], 'auto_shoe_burst': [], 'auto_footstep': [],
    'detectedUntil': 120.0,
    'coverage': [[0.0, 120.0]], 'coverage_motion': [[0.0, 120.0]],
    'coverage_seg': [[0.0, 120.0]],
    'court': court(150, 0.0),
}
proj = {'format': 'tracknet-project', 'version': 2, 'timebase': 'timeline',
        'name': 'ORD 换序测试', 'created': '2026-12-08 21:10:00',
        'updated': '2026-12-08 21:10:00', 'main': A,
        'tracks': tracks, 'ui': {'rate': 1}, 'annot': annot}
with open(proj_path, 'w', encoding='utf-8') as f:
    json.dump(proj, f, ensure_ascii=False, indent=1)
with open(state_path, 'w', encoding='utf-8') as f:
    json.dump({'__project__': {'path': proj_path, 'name': proj['name'], 'main': A},
               '__last__': A}, f, ensure_ascii=False, indent=1)
print('wrote', proj_path, state_path)
