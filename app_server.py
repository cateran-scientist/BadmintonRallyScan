# -*- coding: utf-8 -*-
"""羽毛球视频回合自动检测 —— 本地服务

功能：
  · 打开本地视频（HTTP Range 流式播放，HEVC 自动生成 H.264 代理）
  · 记住每个视频的播放位置/时间轴视图/人工标记/自动检测结果
  · 从当前位置开始的流式自动检测（进度、暂停、终止、实时出结果）
  · 人工标记导出（带视频来源）、回合片段导出、在文件夹中显示

启动：双击 run_annotator.bat
"""
import hashlib
import base64
import ctypes
import glob
import json
import math
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import tempfile
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, quote, unquote

import numpy as np
import cv2

import gapfill

ROOT = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(ROOT, 'app_state.json')
STATE_BACKUP_DIR = os.path.join(ROOT, 'state_backups')
CACHE_DIR = os.path.join(ROOT, 'cache')
LABEL_DIR = os.path.join(ROOT, 'manual_labels')
SIGNAL_DIR = os.path.join(ROOT, 'sig')      # 信号轨道（击球声强度 / 画面运动量）缓存
FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
FFPROBE = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffprobe.exe'
POSE_MODEL_PATH = os.path.join(ROOT, 'models', 'yolov8n-pose.onnx')
_POSE_MODEL = None
_POSE_IN = 'images'
_PERSON_LOCK = threading.RLock()    # 模型加载 + 推理串行化
YOLO_SIZE = 640
YOLO_THREADS = 6
PERSON_CONF = 0.12
HOST = '0.0.0.0'            # 绑所有网卡，局域网设备才能访问
LOOPBACK = '127.0.0.1'      # 健康检查 / 本机浏览器走环回
PORT_DEFAULT = 8766

# ---------------- 检测参数（与 v4 离线算法一致） ----------------
FPS = 30.0
W, H = 640, 360
LAG = 0.3
THR = 20
MINAREA = 20
POLY = np.array([[0.345, 0.50], [0.885, 0.50], [0.945, 1.0], [0.345, 1.0]], np.float32)
AUDIO_HZ, WIN, HOP = 16000, 384, 160
HIT_GATE = 0.034
CHAIN_GAP = 4.2
SPLIT_GAP = 2.0
SPLIT_MOTION = 0.034
MIN_HITS = 4
MIN_SPAN = 2.0
SEG_MOTION = 0.040
PRE, POST = 0.4, 1.0


def _mk_session(path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = YOLO_THREADS
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=['CPUExecutionProvider'])


def _get_models():
    """懒加载：YOLOv8n-pose（人形 + 17 关键点）。"""
    global _POSE_MODEL, _POSE_IN
    if _POSE_MODEL is None:
        with _PERSON_LOCK:
            if _POSE_MODEL is None:
                _POSE_MODEL = _mk_session(POSE_MODEL_PATH)
                _POSE_IN = _POSE_MODEL.get_inputs()[0].name
    return _POSE_MODEL


def _frame_at(path, t):
    """抽取指定时刻的一帧，返回 BGR 图像。"""
    fd, tmp = tempfile.mkstemp(suffix='.jpg', dir=tempfile.gettempdir())
    os.close(fd)
    try:
        subprocess.run([FFMPEG, '-y', '-v', 'error', '-ss', '%.3f' % max(0.0, float(t)),
                        '-i', path, '-frames:v', '1', '-q:v', '2', tmp],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return cv2.imread(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _letterbox_blob(img):
    """等比缩放到 640×640 并留边，返回 blob 与还原参数。"""
    h, w = img.shape[:2]
    size = YOLO_SIZE
    r = min(size / float(w), size / float(h))
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True)
    return np.ascontiguousarray(blob), r, dx, dy


def _pose_region(img, x0, y0, conf=PERSON_CONF):
    """对图像区域跑姿态模型，返回 [(bbox, score, kpts)]，坐标换回整帧。

    kpts 为 17 个 COCO 关键点的 [x, y, 置信度]，整帧像素坐标。
    """
    blob, r, dx, dy = _letterbox_blob(img)
    out = _get_models().run(None, {_POSE_IN: blob})[0][0].T
    res = []
    for row in out:
        s = float(row[4])
        if s < conf:
            continue
        x, y, w, h = row[:4]
        kpts = []
        if len(row) >= 5 + 17 * 3:
            for k in range(17):
                kx, ky, kc = row[5 + k * 3: 8 + k * 3]
                kpts.append([(float(kx) - dx) / r + x0,
                             (float(ky) - dy) / r + y0,
                             float(kc)])
        res.append(([(x - w / 2 - dx) / r + x0, (y - h / 2 - dy) / r + y0,
                     (x + w / 2 - dx) / r + x0, (y + h / 2 - dy) / r + y0], s, kpts))
    return res


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0, 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    mn = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (inter / ua if ua > 0 else 0.0), (inter / mn if mn > 0 else 0.0)


def _nms_people(items, iou_thr=0.45):
    """单帧去重：标准 NMS，只按框重合度删重复，不做包含合并。

    文档建议单帧用 0.45~0.5；包含合并（contain > 0.8）会把前后遮挡的
    两个人并成一个人，导致后面的人消失。跨图块的融合另行处理。
    """
    if len(items) <= 1:
        return items
    order = sorted(range(len(items)), key=lambda i: -items[i][1])
    keep = []
    for i in order:
        if all(_box_iou(items[i][0], items[j][0])[0] <= iou_thr for j in keep):
            keep.append(i)
    return [items[i] for i in keep]


def _merge_people(items):
    """同一人的多次检测（整帧/分块）融合：框取最大的那个，分数取最高，关键点跟主框走。"""
    n = len(items)
    if n <= 1:
        return items
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            iou, contain = _box_iou(items[i][0], items[j][0])
            if iou > 0.3 or contain > 0.8:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    merged = []
    for idxs in groups.values():
        main = max(idxs, key=lambda i: (items[i][0][2] - items[i][0][0]) *
                                       (items[i][0][3] - items[i][0][1]))
        merged.append((list(items[main][0]), max(items[i][1] for i in idxs),
                       items[main][2]))
    return merged


def _foot_x(bbox, kp):
    """旧口径（已停用，只留作回退）：脚点 x = 躯干中点，y 一律框底。"""
    if kp:
        xs = [kp[i][0] for i in (5, 6, 11, 12)
              if i < len(kp) and kp[i][2] >= 0.2]
        if len(xs) >= 2:
            return sum(xs) / len(xs)
    return (bbox[0] + bbox[2]) / 2.0


FOOT_K = 0.46        # v2 口径的踝→脚底外推系数；v3（§27）起不再参与计算，留作旧实验脚本引用


def _foot_point(bbox, kp):
    """脚点（口径见《人形检测任务书》§27，用户 2026-12-06 20:14 口述，三步，不许改）：

    1) a = 两脚踝高度差的一半 = |y(踝15) − y(踝16)| / 2。
    2) M = 躯干中心到框底的垂足 = (躯干 x, 框底 y)。
    3) 脚点 = M 点上方距离 a 的点 = (躯干 x, 框底 y − a)。

    退化：没找到脚踝（任一踝缺失或置信度 <0.2，算不出高度差）、
          或两踝重合（高度差为 0，a = 0）→ 脚点即 M。

    躯干 x = 肩 5/6 + 髋 11/12 中置信度 ≥0.2 的点的水平均值，不足 2 个退回框中点。
    v3 起膝（13/14）不参与；bbox/kp 都是整帧像素坐标，返回 (x, y) 像素。
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    tx = (x1 + x2) / 2.0
    if kp:
        xs = [kp[i][0] for i in (5, 6, 11, 12)
              if i < len(kp) and kp[i][2] >= 0.2]
        if len(xs) >= 2:
            tx = sum(xs) / len(xs)
    a = 0.0
    if kp and len(kp) > 16:
        al, ar = kp[15], kp[16]
        if al[2] >= 0.2 and ar[2] >= 0.2:
            a = abs(al[1] - ar[1]) / 2.0
    return tx, y2 - a


def _detect_people_img(img, prev, t, bands=False, crop=None, poly=None, ground=None):
    """YOLO 姿态检测人形；脚点口径见 _foot_point（§27：框底垂足 − 半踝高差）。

    躯干中点 = 左右肩（5/6）+ 左右髋（11/12）中置信度 ≥0.2 的点的水平均值；
    有效点不足 2 个时退回框底中点。竖直方向仍取框底 y2。

    crop=(x0,y0,x1,y1) 时只在该矩形里推理（球场 2.1 m 长方体投影的外接框）。
    poly 是同一长方体在整帧上的投影多边形（像素点），框外像素涂 114 灰，
    避免把场外人员送进模型；ground 是地面场地四边形（整帧像素点），
    脚点不在其中的检测直接丢弃。坐标仍换回整帧。

    bands：**默认关闭**（2026-12-08 用户决定）。
      3 条竖带 = 沿 x 三分、只取上半幅 62% 高、相邻带重叠 6% 的三块裁片，各跑一次推理。
      实测（0:00–0:10，300 帧，任务书 §16.5）：竖带每帧多 0.65 个重复框（同一个人的半截框，
      底边正好卡在带子下边界，IoU≈0.13 所以 NMS 0.45 删不掉），真检出增益约 0~7 个 / 300 帧，
      耗时 264 → 68 ms/帧。结论是净亏，故关掉；想再试就显式传 bands=True。
    """
    if img is None:
        return {'people': [], 't': float(t), 'error': 'frame'}
    ih, iw = img.shape[:2]
    ox = oy = 0
    sub = img
    if crop:
        cx0, cy0, cx1, cy1 = [int(v) for v in crop]
        cx0, cy0 = max(0, cx0), max(0, cy0)
        cx1, cy1 = min(iw, cx1), min(ih, cy1)
        if cx1 - cx0 >= 32 and cy1 - cy0 >= 32:
            ox, oy = cx0, cy0
            sub = img[cy0:cy1, cx0:cx1]
    sh, sw = sub.shape[:2]
    if poly is not None and len(poly) >= 3:
        # 2.1 m 长方体投影多边形之外涂成 letterbox 灰，模型看不到场外画面
        sub = sub.copy()
        m = np.zeros((sh, sw), np.uint8)
        q = np.round(np.asarray(poly, np.float32) - np.float32([ox, oy])).astype(np.int32)
        cv2.fillPoly(m, [q], 255)
        sub[m == 0] = 114
    with _PERSON_LOCK:
        items = _pose_region(sub, ox, oy)
        if bands:
            band = int(sh * 0.62)
            for xi in range(3):
                x0 = int(max(0, sw * (xi / 3.0 - 0.06)))
                x1 = int(min(sw, sw * ((xi + 1) / 3.0 + 0.06)))
                items += _pose_region(sub[0:band, x0:x1], ox + x0, oy)
    people = []
    for b, s, kp in _nms_people(items, 0.45):
        x1, y1, x2, y2 = [float(v) for v in b]
        if y2 < ih * 0.28:
            continue
        fx, fy = _foot_point(b, kp)
        # 脚点不在场地四边形内的，视为场外人员
        if ground is not None and len(ground) >= 3:
            if cv2.pointPolygonTest(np.asarray(ground, np.float32),
                                    (fx, fy), False) < 0:
                continue
        people.append({
            'bbox': [x1 / iw, y1 / ih, x2 / iw, y2 / ih],
            'foot': [fx / iw, fy / ih],
            'score': round(float(s), 3),
            'kpts': [[round(x / iw, 4), round(y / ih, 4), round(c, 3)]
                     for x, y, c in kp],
        })
    people.sort(key=lambda p: -p['score'])
    return {'people': people[:16], 't': float(t), 'size': [iw, ih]}


STATE_LOCK = threading.RLock()
SAVE_LOCK = threading.Lock()
STATE = {}
# 球场标定：每条线两端 + 类别。前端可拖动端点/线身，右键改类别。
# 类别：left/right=左右边线，near/far=近端/远端底线，net=球网地面投影，
#       net_band=网带，post_l/post_r=左右立柱（net~post 这四线构成网面平面）。
COURT_TYPES = ('left', 'right', 'near', 'far', 'net', 'net_band', 'post_l', 'post_r')
# 内建标线的显示名。前端把线名当显示用、type 当几何身份：
#   · 内建线可以改名（name 字段），但内建名本身是保留字，自定义线不许占用；
#   · 用户自己加的参考线 type='extra'，只有名字、不参与单应/分区计算。
COURT_TYPE_NAMES = {'left': '左边线', 'right': '右边线', 'near': '近端底线', 'far': '远端底线',
                    'net': '球网投影', 'net_band': '网带', 'post_l': '左立柱', 'post_r': '右立柱'}
COURT_BUILTIN_NAMES = tuple(COURT_TYPE_NAMES[t] for t in COURT_TYPES)
COURT_EXTRA_TYPE = 'extra'
COURT_NAME_MAX = 14
# ★ 已下线的内建参考线（2026-12-08 用户要求去掉「远端发球底线 / 近端发球底线」）。
#   旧页面（没刷新过）或旧状态文件里可能还带着这两条，一律丢弃，不许再落盘。
COURT_RETIRED = ('service_near', 'service_far')
COURT_RETIRED_NAMES = ('近端发球底线', '远端发球底线')
COURT_DEFAULT = {
    'lines': [
        {'p1': [0.108, 0.675], 'p2': [0.905, 0.765], 'type': 'net'},
        {'p1': [0.108, 0.495], 'p2': [0.905, 0.585], 'type': 'net_band'},
        {'p1': [0.108, 0.675], 'p2': [0.108, 0.495], 'type': 'post_l'},
        {'p1': [0.905, 0.765], 'p2': [0.905, 0.585], 'type': 'post_r'},
        {'p1': [0.550, 1.000], 'p2': [0.000, 0.600], 'type': 'left'},
        {'p1': [1.000, 0.930], 'p2': [0.735, 0.470], 'type': 'right'},
        {'p1': [0.550, 1.000], 'p2': [1.000, 0.930], 'type': 'near'},
        {'p1': [0.000, 0.600], 'p2': [0.735, 0.470], 'type': 'far'},
    ]
}


def _norm_pt(v):
    if isinstance(v, (list, tuple)) and len(v) == 2:
        try:
            x, y = float(v[0]), float(v[1])
        except (TypeError, ValueError):
            return None
        return [min(1.0, max(0.0, x)), min(1.0, max(0.0, y))]
    return None


def normalize_court(c):
    raw_lines = []
    had_list = isinstance(c, dict) and isinstance(c.get('lines'), list)
    if had_list:
        for ln in c['lines'][:40]:
            if not isinstance(ln, dict):
                continue
            p1, p2 = _norm_pt(ln.get('p1')), _norm_pt(ln.get('p2'))
            if not p1 or not p2:
                continue
            name = ln.get('name')
            name = name.strip()[:COURT_NAME_MAX] if isinstance(name, str) else ''
            raw_lines.append({'p1': p1, 'p2': p2, 'type': ln.get('type'), 'name': name})
    elif isinstance(c, dict) and 'net_l' in c:
        # 旧版 6 点标定 → 线
        old = {k: _norm_pt(c.get(k)) for k in
               ('net_l', 'net_r', 'left_near', 'left_far', 'right_near', 'right_far')}
        conv = [
            ('net', 'net_l', 'net_r'), ('left', 'left_near', 'left_far'),
            ('right', 'right_near', 'right_far'), ('near', 'left_near', 'right_near'),
            ('far', 'left_far', 'right_far')]
        for typ, a, b in conv:
            if old.get(a) and old.get(b):
                raw_lines.append({'p1': old[a], 'p2': old[b], 'type': typ, 'name': ''})
    # 内建线：同一类别只留最长的一条；自定义线：必须有名字、且不与内建名/其它线重名。
    # ★ 用户删掉的内建线不再自动补回来（2026-12-08：右键菜单可以删线了）。
    best, extras = {}, []
    for ln in raw_lines:
        typ = ln['type']
        if typ in COURT_RETIRED or ln['name'] in COURT_RETIRED_NAMES:
            continue                      # 已下线的发球底线：丢弃（含旧页面回写）
        if typ in COURT_TYPES:
            d = (ln['p2'][0] - ln['p1'][0]) ** 2 + (ln['p2'][1] - ln['p1'][1]) ** 2
            if typ not in best or d > best[typ][0]:
                best[typ] = (d, ln['p1'], ln['p2'], ln['name'])
        elif ln['name']:
            extras.append(ln)
    used = set(COURT_BUILTIN_NAMES)
    lines = []
    for t in ('net', 'net_band', 'post_l', 'post_r', 'left', 'right', 'near', 'far'):
        if t not in best:
            continue
        _d, p1, p2, name = best[t]
        item = {'p1': p1, 'p2': p2, 'type': t}
        if name and name != COURT_TYPE_NAMES.get(t) and name not in used:
            item['name'] = name
            used.add(name)
        lines.append(item)
    for e in extras:
        if e['name'] in used:
            continue
        used.add(e['name'])
        lines.append({'p1': e['p1'], 'p2': e['p2'],
                      'type': COURT_EXTRA_TYPE, 'name': e['name']})
    if not lines and not raw_lines and not had_list:
        # 完全没有标定（新项目 / 老状态迁移）：给一套默认线当起点。
        # ★ 显式传了 lines:[] （用户把线全删了）就尊重删除，不补回来。
        lines = [{'p1': list(d['p1']), 'p2': list(d['p2']), 'type': d['type']}
                 for d in COURT_DEFAULT['lines']]
    out = {'lines': lines}
    if isinstance(c, dict):
        try:
            # 网高像素：服务端字段叫 net_px；前端对象里叫 netPx（tracksPayload 原样回传这个键）
            npx = float(c['net_px'] if c.get('net_px') is not None else c.get('netPx'))
            if npx > 0:
                out['net_px'] = npx
        except (TypeError, ValueError, KeyError):
            pass
    return out


# ---------------- 多视频轨道 ----------------
# 一个「项目」仍然是第一视频（key 就是它的路径），tracks 存在该视频的状态里。
# tracks[0] 恒为主视频：不可删、不能有多条场地标定（用户 2026-12-08 定）。
# offset = 该视频自己的 0:00 落在时间轴上的位置（秒，可负）。
MAX_TRACKS = 6

# 多轨合集导出到手机上播放，画布按「手机竖屏全屏」＝ 1080×1920（9:16）。
# 浏览器窗口是横屏的，两者不是一块画布，排版要在各自的画布上分别算（用户 2026-12-08 定）。
MULTI_W = 1080
MULTI_H = 1920


def normalize_tracks(st, path):
    """规范化 st['tracks']；旧项目没有 tracks 时用 st['court'] 迁移成第 1 轨的一条标定。

    第一轨可以有**多条**场地标定（相机中途动过 / 由副轨继承来的）。其中 courts[0]
    （时间最早那条）会回写到 st['court']，因为**机标 / 脚点只认这一条单应**；
    其余标定对机标无效，只对按时间取生效标定的代码有用（画面裁剪、标定层显示等，
    见 court_at() 与前端 courtOfTrackAt()）。2026-12-08 晚用户明确：多条一律保留，不许截断。
    """
    main = os.path.abspath(path)
    raw = st.get('tracks')
    out = []
    if isinstance(raw, list):
        for i, tr in enumerate(raw[:MAX_TRACKS]):
            if not isinstance(tr, dict):
                continue
            p = tr.get('path') or (main if i == 0 else '')
            if not p:
                continue
            p = main if i == 0 else os.path.abspath(p)
            courts = []
            for c in (tr.get('courts') or [])[:20]:
                if not isinstance(c, dict):
                    continue
                try:
                    t = max(0.0, float(c.get('t', 0)))
                except (TypeError, ValueError):
                    t = 0.0
                courts.append({'t': round(t, 2), 'court': normalize_court(c.get('court'))})
            courts.sort(key=lambda x: x['t'])
            try:
                off = float(tr.get('offset') or 0.0)
            except (TypeError, ValueError):
                off = 0.0
            fpv = str(tr.get('fp') or '')
            if not fpv:
                fpv = str((video_fp(p) or {}).get('hash') or '')
            out.append(dict(
                path=p,
                name=str(tr.get('name') or os.path.basename(p)),
                offset=round(off, 3),
                on=bool(tr.get('on', True)),
                muted=bool(tr.get('muted', i > 0)),
                aud=bool(tr.get('aud', True)),
                dur=float(tr.get('dur') or 0.0),
                w=int(tr.get('w') or 0), h=int(tr.get('h') or 0),
                # 视频指纹（《项目管理任务书》§3）：由 project_snapshot 按实际文件现算。
                # 规范化时**必须原样留住** —— 这里丢了，项目文件里的 fp 每次保存都会被抹掉。
                fp=fpv,
                courts=courts))
    if not out:
        courts = []
        if st.get('court'):
            courts = [{'t': 0.0, 'court': normalize_court(st['court'])}]
        out = [dict(path=main, name=os.path.basename(main), offset=0.0, on=True,
                    muted=False, aud=True, dur=0.0, w=0, h=0,
                    fp=str((video_fp(main) or {}).get('hash') or ''), courts=courts)]
    out[0]['path'] = main
    out[0]['name'] = out[0]['name'] or os.path.basename(main)
    # 主轨的多条标定一律保留（2026-12-08 晚用户改口：删第一轨时第二轨带过来的标定
    # 全部留着，不再只留第一条）。下面回写的 st['court'] 是「机标唯一认的那条」= 最早一条；
    # 其余几条只影响画面裁剪 / 显示，机标不看它们。
    if out[0]['courts']:
        st['court'] = out[0]['courts'][0]['court']
    st['tracks'] = out
    return out


def court_at(track, t):
    """该轨道在 t 时刻生效的场地标定：t 之前最近的一条；前面没有就用第一条。"""
    cs = (track or {}).get('courts') or []
    if not cs:
        return None
    best = None
    for c in cs:
        if float(c.get('t') or 0) <= t + 1e-6:
            best = c
        else:
            break
    return (best or cs[0]).get('court')


def _court_line_feats(p1, p2, w, h):
    x1, y1 = p1[0] * w, p1[1] * h
    x2, y2 = p2[0] * w, p2[1] * h
    ln = math.hypot(x2 - x1, y2 - y1)
    ang = math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0
    return ln, ang, ((x1 + x2) / 2, (y1 + y2) / 2)


def _pt_line_dist(px, py, p1, p2, w, h):
    x1, y1 = p1[0] * w, p1[1] * h
    x2, y2 = p2[0] * w, p2[1] * h
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return math.hypot(px - x1, py - y1)
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / math.hypot(dx, dy)


def _seg_intersect_norm(a1, a2, b1, b2):
    """两条归一化线段所在直线的交点；平行返回 None。"""
    ax, ay = a1; bx, by = a2; cx, cy = b1; dx, dy = b2
    den = (ax - bx) * (cy - dy) - (ay - by) * (cx - dx)
    if abs(den) < 1e-9:
        return None
    t = ((ax - cx) * (cy - dy) - (ay - cy) * (cx - dx)) / den
    return [ax + t * (bx - ax), ay + t * (by - ay)]


def _merge_collinear(segs, w, h):
    """把同一条白线被 Hough 切碎的相邻段合并成长线。"""
    out = []
    for ln, ang, mid, p1, p2 in sorted(segs, key=lambda s: s[0], reverse=True):
        dx = (p2[0] - p1[0]) * w
        dy = (p2[1] - p1[1]) * h
        L = math.hypot(dx, dy)
        if L < 1:
            continue
        merged = False
        for k in out:
            ka, kp1, kp2 = k[1], k[3], k[4]
            if min(abs(ang - ka), 180 - abs(ang - ka)) > 6:
                continue
            if (_pt_line_dist(p1[0] * w, p1[1] * h, kp1, kp2, w, h) > w * 0.012 or
                    _pt_line_dist(p2[0] * w, p2[1] * h, kp1, kp2, w, h) > w * 0.012):
                continue
            kdx = (kp2[0] - kp1[0]) * w
            kdy = (kp2[1] - kp1[1]) * h
            kL = math.hypot(kdx, kdy)
            if kL < 1:
                continue
            ku = (kdx / kL, kdy / kL)

            def proj(p):
                return (p[0] - kp1[0]) * w * ku[0] + (p[1] - kp1[1]) * h * ku[1]

            a0, a1 = sorted([proj(kp1), proj(kp2)])
            b0, b1 = sorted([proj(p1), proj(p2)])
            if max(a0, b0) - min(a1, b1) > w * 0.08:
                continue
            lo, hi = min(a0, b0), max(a1, b1)
            q1 = [kp1[0] + ku[0] * lo / w, kp1[1] + ku[1] * lo / h]
            q2 = [kp1[0] + ku[0] * hi / w, kp1[1] + ku[1] * hi / h]
            mln, mang, mmid = _court_line_feats(q1, q2, w, h)
            k[0], k[1], k[2], k[3], k[4] = mln, mang, mmid, q1, q2
            merged = True
            break
        if not merged:
            out.append([ln, ang, mid, p1, p2])
    return [tuple(x) for x in out]


def detect_court_lines(path, t):
    """抽当前帧，检测场内白色长线，并尽量自动分类。
    返回 {'lines': [...], 'size': [w, h]}。"""
    import cv2
    fd, tmp = tempfile.mkstemp(suffix='.jpg')
    os.close(fd)
    try:
        subprocess.run([FFMPEG, '-y', '-v', 'error', '-ss', '%.3f' % max(0.0, t),
                        '-i', path, '-frames:v', '1', tmp],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=40)
        img = cv2.imread(tmp)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if img is None:
        return {'lines': [], 'error': '抽帧失败'}
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 118), (180, 75, 255))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges = cv2.Canny(white, 50, 150)
    edges[:int(h * 0.36)] = 0            # 只看场内，避开墙面/灯
    raw = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=38,
                          minLineLength=int(w * 0.10), maxLineGap=int(w * 0.04))
    segs = []
    if raw is not None:
        for x1, y1, x2, y2 in np.asarray(raw).reshape(-1, 4):
            p1 = [x1 / w, y1 / h]
            p2 = [x2 / w, y2 / h]
            ln, ang, mid = _court_line_feats(p1, p2, w, h)
            segs.append((ln, ang, mid, p1, p2))
    kept = _merge_collinear(segs[:60], w, h)
    kept.sort(reverse=True)
    kept = kept[:16]

    # 黄色网柱底部 → 球网地面投影；找不到就用内置初值，避免网线乱飞
    net = {'p1': [0.108, 0.675], 'p2': [0.905, 0.765]}
    ymask = cv2.inRange(hsv, (12, 85, 85), (42, 255, 255))
    ymask = cv2.morphologyEx(ymask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(ymask, 8)
    posts = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        base = y + bh
        if (bh >= h * 0.09 and bw <= w * 0.06 and area >= 150 and
                h * 0.50 < base < h * 0.86):
            posts.append((x + bw / 2, base, area, bh))
    lefts = [p for p in posts if p[0] < w * 0.30]
    rights = [p for p in posts if w * 0.78 < p[0] < w * 0.96]
    net_px = None
    net_lines = [{'p1': list(d['p1']), 'p2': list(d['p2']), 'type': d['type']}
                 for d in COURT_DEFAULT['lines']
                 if d['type'] in ('net', 'net_band', 'post_l', 'post_r')]
    if lefts and rights:
        lp = max(lefts, key=lambda p: p[2])
        rp = max(rights, key=lambda p: p[2])
        net_px = (lp[3] + rp[3]) / 2.0
        lb = [lp[0] / w, lp[1] / h]
        lt = [lp[0] / w, (lp[1] - lp[3]) / h]
        rb = [rp[0] / w, rp[1] / h]
        rt = [rp[0] / w, (rp[1] - rp[3]) / h]
        net_lines = [
            {'p1': lb, 'p2': rb, 'type': 'net'},
            {'p1': lt, 'p2': rt, 'type': 'net_band'},
            {'p1': lb, 'p2': lt, 'type': 'post_l'},
            {'p1': rb, 'p2': rt, 'type': 'post_r'},
        ]

    lines = [dict(l) for l in net_lines]
    net = net_lines[0]
    net_mid_y = (net['p1'][1] + net['p2'][1]) / 2

    # 边线：与网线交点靠近左右网柱的斜线，取最长的一条
    left_best = right_best = None
    for ln, ang, mid, p1, p2 in kept:
        if not (17 <= ang <= 85 or 95 <= ang <= 163):
            continue
        it = _seg_intersect_norm(p1, p2, net['p1'], net['p2'])
        if not it:
            continue
        if -0.2 <= it[0] <= 0.35:
            if not left_best or ln > left_best[0]:
                left_best = (ln, p1, p2)
        elif 0.65 <= it[0] <= 1.2:
            if not right_best or ln > right_best[0]:
                right_best = (ln, p1, p2)
    if left_best:
        lines.append({'p1': left_best[1], 'p2': left_best[2], 'type': 'left'})
    if right_best:
        lines.append({'p1': right_best[1], 'p2': right_best[2], 'type': 'right'})

    # 底线：横向线里离网最远/最近的两条
    far_best = near_best = None
    for ln, ang, mid, p1, p2 in kept:
        if not (ang < 17 or ang > 163):
            continue
        if _pt_line_dist(mid[0], mid[1], net['p1'], net['p2'], w, h) < w * 0.02:
            continue
        my = mid[1] / h
        if my < net_mid_y - 0.03:
            if not far_best or my < far_best[0]:
                far_best = (my, p1, p2)
        elif my > net_mid_y + 0.03:
            if not near_best or my > near_best[0]:
                near_best = (my, p1, p2)
    if far_best:
        lines.append({'p1': far_best[1], 'p2': far_best[2], 'type': 'far'})
    if near_best:
        lines.append({'p1': near_best[1], 'p2': near_best[2], 'type': 'near'})

    # 没检测到的类别用内置初值兜底，保证 5 条线齐全；右键改类别时会替换掉
    for typ, present in (('left', left_best), ('right', right_best),
                         ('near', near_best), ('far', far_best)):
        if present:
            continue
        for d in COURT_DEFAULT['lines']:
            if d['type'] == typ:
                lines.append({'p1': list(d['p1']), 'p2': list(d['p2']), 'type': typ})
                break

    # 5 条场地线 + 3 条网面线（网带/左右立柱），不输出未分类
    uniq = {}
    for l in lines:
        typ = l.get('type')
        if typ not in COURT_TYPES:
            continue
        if typ not in uniq:
            uniq[typ] = l
    order = ('net', 'net_band', 'post_l', 'post_r', 'left', 'right', 'near', 'far')
    return {'lines': [uniq[t] for t in order if t in uniq],
            'size': [w, h], 'net_px': net_px}

TOKENS = {}          # token -> path
CURRENT = {'path': None}
# 多个网页各开一个视频：作业、播放头、调度开关全部按视频路径分开存，
# 这样两个标签页可以同时机标/播放，互不顶掉。
JOBS = {}            # key_of(path) -> DetectJob
JOB_GEN = {}         # key_of(path) -> 每起一个新作业 +1；前端靠它发现「作业被换过」
PROXIES = {}         # key_of(path) -> 可播放副本生成进度
CLIP_LOCK = threading.Lock()
CLIPS = {}           # key_of(path) -> 片段导出进度
# 导出片段时往前多带 1 秒：机标回合起点常比真实发球晚一点，
# 只影响切片/导出，不改时间轴上的回合数据。
LEAD_IN = 1.0
# 0.25× 保音高慢放音频（ffmpeg atempo 生成，后台线程，不阻塞播放）
SLOW_LOCK = threading.Lock()
SLOWS = {}           # 慢放音频输出文件 -> 生成状态

# ---------------- 缺口驱动的机标调度 ----------------
# 需求（2026-11-29）：播放时不要「一改位置就整体重扫」，
# 改成盯着「当前播放位置后面 0~30s」有没有机标数据缺口；
# 有缺口就立刻切过去补，补完接着补下一个，一直补到整片没有缺口为止。
#
# 覆盖账本：st['coverage'] = [[a, b], ...] —— 哪些时间已经被完整扫过（有完整机标数据）。
# 缺口    ：账本在 [0, 片长] 上的补集。
PLAY = {}        # key_of(path) -> {'path','t','playing','at'} 播放头位置 / 播放状态
SUP = {}         # key_of(path) -> {'manual','stopped'} 每个视频自己的调度开关
# 'stopped'：用户点过「终止」→ 缺口调度不要再自己起新作业。
# 之前按了终止、只要视频还在播，调度器 0.5s 内就把作业重新起起来，
# 用户看着像「终止按钮没用」。只有用户重新点「机标」或重新播放视频才解除。
# 播放头超过这么久没上报 → 认为这个标签页已经不播了（切视频后不会一直空扫）。
PLAY_TIMEOUT = 15.0
GAP_WINDOW = 30.0        # 播放头后面的观察窗（秒）
# 扫描余量默认 0：缺口调度只决定「下一个扫哪一段」，不改变「怎么扫」，
# 这样机标结果和旧路径逐拍一致（实测 ±0.35s 匹配 100%）。
# 加余量（>0）反而会切掉卡在两段之间的回合（F1 0.66 → 0.62），别开。
GAP_MARGIN = 0.0
# 缺口落在扫描位置前沿这么多秒以内 → 算「马上就扫到」，不打断当前作业。
# 太小会不停打断重启（白白浪费已扫的进度），太大则该补的地方拖着不补。
GAP_SLACK = 5.0
# 用户刚点过「机标」按钮后的这段时间里，缺口调度别插队。
# 否则：用户点机标 → 服务端杀旧作业换新作业 → 监督线程恰好在这个空档里
# 抢先起了一个**后台**作业 → 用户点的前台机标被降级，画面不再跟着走。
USER_ACTION_GRACE = 3.0
_LAST_USER_ACTION = {}   # key_of(path) -> 时间戳
_DUR = {}                # key_of(path) -> 视频时长
SUP_WAKE = threading.Event()


def glog(msg):
    """缺口调度的决策日志（写到临时目录，出问题好回看）。

    行首带进程号：同一台机器上可能同时有好几个服务实例在跑。
    """
    try:
        import tempfile
        p = os.path.join(tempfile.gettempdir(), 'tracknet_gap_debug.log')
        with open(p, 'a', encoding='utf-8') as f:
            f.write('%d %.3f %s\n' % (os.getpid(), time.time(), msg))
    except Exception:
        pass



def load_state():
    try:
        with open(STATE_FILE, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


# app_state 是按「视频绝对路径」分键的：视频一删 / 一挪，那个键就成了孤儿。
# 这些字段里只要有一个非空，就说明这个键下有人工（或机标）的成果。
# ★ `tracks` 不算：它只记「这个视频怎么打开」（路径 / offset），不是标过什么；
#   放进「算空」这一侧，删掉视频后剩下的空壳才能清掉（项目文件里有真正的 tracks）。
_MARK_FIELDS = ('manual', 'hits', 'landings', 'events', 'man_events', 'neg_hits',
                'hits_audible', 'vhit_manual', 'shoe_cont', 'shoe_burst', 'footstep',
                'auto_lands', 'auto_shoe_cont', 'auto_shoe_burst', 'auto_footstep',
                'auto', 'auto_final', 'auto_hits', 'coverage', 'coverage_motion',
                'coverage_seg', 'idlabel')

# ★★ 2026-12-10 用户拍板「数据只有一个主人」：已经归属某个项目的视频，标注只在项目文件里，
# app_state 不再同步存一份。落盘时把这些字段从「当前项目主视频」那条里剥掉，只留会话信息
# （path / time / viewStart / viewSpan / tracks / ui / updated / _timebase）。
# 动机：12-09 那次「人标看着全没了」就是两份副本打架 —— 一份旧一份新，谁也说不清谁是真的。
# 代价（用户已知并同意）：不开项目、直接把 annot.mp4 拖进页面，标注是空的；要看标注请打开项目。
_PROJ_STRIP = _MARK_FIELDS + ('court', 'auto_final_stamp', 'detectedUntil')

# 「哪个视频归属哪个项目文件」的登记表（STATE 的特殊键，随 app_state 落盘）。
# 关掉项目后也要记得 —— 否则在页面上直接打开 annot.mp4，标注副本又会写回来。
OWNERS_KEY = '__owners__'


def owner_register(main, proj_path):
    """记下「这个视频归属哪个项目文件」（落盘时据此不存标注副本）。"""
    if not main or not proj_path:
        return
    try:
        k = os.path.normcase(os.path.abspath(main))
        pj = os.path.abspath(proj_path)
    except (OSError, ValueError):
        return
    with STATE_LOCK:
        m = STATE.get(OWNERS_KEY)
        if not isinstance(m, dict):
            m = {}
            STATE[OWNERS_KEY] = m
        if m.get(k) != pj:
            m[k] = pj


def owner_of(path):
    """这条视频归属的项目文件；没登记过返回 ''。"""
    if not path:
        return ''
    try:
        k = os.path.normcase(os.path.abspath(path))
    except (OSError, ValueError):
        return ''
    with STATE_LOCK:
        m = STATE.get(OWNERS_KEY)
        if isinstance(m, dict):
            v = m.get(k)
            if v:
                return str(v)
            # 兼容：早期写进去的键没归一化（大小写 / 斜杠写法不同），逐个比一次
            for kk, vv in m.items():
                try:
                    if os.path.normcase(os.path.abspath(kk)) == k:
                        return str(vv)
                except (OSError, ValueError):
                    continue
        # ★ 兜底：owners 只由「打开项目 / 保存项目」写，重启后还没开过项目时是空的
        #   （12-10 13:4x 实际就是这个状态）。这时退一步查最近项目列表 __recent__
        #   —— 它也是 app_state 的一部分，里面记着每个项目的主视频。
        #   只认项目文件还在的条目；取最近用过的那条。
        rec = [r for r in (STATE.get('__recent__') or []) if isinstance(r, dict)]
    best, best_key = '', None
    for it in rec:
        try:
            if os.path.normcase(os.path.abspath(it.get('main') or '')) != k:
                continue
        except (OSError, ValueError):
            continue
        ap = str(it.get('path') or '')
        if not ap or not os.path.isfile(ap):
            continue                # 项目文件已经不在了：这条视频没有主人，别拦着
        # 可写的项目优先：同一条视频可能还被一个「只读副本」指着（45 号现场），
        # 提示语得报用户真正能改的那个项目文件。
        key = (0 if project_readonly(ap) else 1, float(it.get('at') or 0))
        if best_key is None or key > best_key:
            best, best_key = ap, key
    return best


def _proj_key_set():
    """落盘时要剥掉标注的视频路径集合：当前项目主视频 + 已登记的归属视频。

    ★ 2026-12-10 用户逐条否掉了上一版的所有例外，口径是「没有例外」：
      - 「还没归属项目的视频」不存在 —— 视频只能加进项目；
      - 「还没另存为的新项目」不存在 —— 必须先建项目文件才能开始工作；
      - 只读项目 ⇒ 当场告诉用户不能写、不会存（`_readonly_blocks`），不往 app_state 兜底；
      - 项目文件被删 / 挪走 ⇒ 保存时照原路径写盘，写失败当场提示（不兜底）。
    不兜底的理由：双写正是 12-09「人标看着全没了」的病根 —— 两份副本，谁也说不清谁是真的。
    """
    keys = set()
    with PROJ_LOCK:
        main = PROJECT['main']
    if main:
        try:
            keys.add(os.path.normcase(os.path.abspath(main)))
        except (OSError, ValueError):
            pass
    with STATE_LOCK:
        m = STATE.get(OWNERS_KEY)
        pairs = list(m.keys()) if isinstance(m, dict) else []
    for k in pairs:
        try:
            keys.add(os.path.normcase(os.path.abspath(k)))
        except (OSError, ValueError):
            keys.add(k)
    return keys


# 请求里带了这些字段，就是在「写标注」——只读 / 归属别处时都要当场说清楚，不能悄悄吞掉。
_ANNOT_KEYS = ('manual', 'hits', 'neg_hits', 'landings', 'hits_audible', 'man_events',
               'shoe_cont', 'shoe_burst', 'footstep', 'vhit_manual', 'court', 'tracks')


def _owned_elsewhere(path):
    """这条视频归属某个项目文件，可现在开的不是它 ⇒ 改动没地方落盘。

    用户口径：不存在「无项目的视频」（视频只能在项目里），所以正常走不到这儿；
    真撞上了也不许偷偷写 app_state，直接告诉用户先打开那个项目。
    """
    if not path or project_owns(path):
        return ''
    return owner_of(path)


def _readonly_blocks(path, b):
    """只读项目要写标注 ⇒ 返回提示语（用户口径：明确提示不能写，改动不会存）。"""
    if not project_owns(path):
        return ''
    with PROJ_LOCK:
        ro = bool(PROJECT['readonly'])
    if ro and any(k in b for k in _ANNOT_KEYS):
        return '这是只读项目：不能写，改动不会保存（项目文件带只读属性）'
    return ''


def _disk_view(state, proj_keys):
    """写盘视图：项目主视频那条只留会话字段。

    `proj_keys` 是 normcase 过的路径集合；空集表示没有项目（照原样落盘）。
    返回浅拷贝，不动内存里的 STATE —— 页面还在用那份完整数据。
    """
    if not proj_keys or not isinstance(state, dict):
        return state
    out = dict(state)
    for k, v in state.items():
        if str(k).startswith('__') or not isinstance(v, dict):
            continue
        try:
            if os.path.normcase(os.path.abspath(k)) not in proj_keys:
                continue
        except (OSError, ValueError):
            continue
        out[k] = {f: x for f, x in v.items() if f not in _PROJ_STRIP}
    return out


def prune_empty_dead_states(state):
    """删掉「视频文件已经不在了、而且一条标注都没有」的键，返回被删的键。

    ★ 只清空壳：有半点标注就留着 —— 视频可能只是暂时没挂上（移动盘 / 网络盘）。
    2026-12-10 用户删掉几个试拍视频后，这类死键会积在 app_state.json 里。
    """
    dead = []
    for k in list(state.keys()):
        if str(k).startswith('__') or not isinstance(state[k], dict):
            continue
        try:
            if os.path.exists(k):
                continue
        except (OSError, ValueError):
            continue
        v = state[k]
        if any(v.get(f) for f in _MARK_FIELDS):
            continue
        dead.append(k)
    for k in dead:
        state.pop(k, None)
    return dead


# ---------------- 一次性删除名单 ----------------
# `_exp/state_drop.txt`：一行一个「视频文件名结尾」（`#` 开头是注释）。启动时按它删 state 键，
# 删完把名单删掉，不会重复执行。
# ★ 为什么不能光改磁盘：状态在进程内存里，改完磁盘进程下一次保存又写回来了 ——
#   只有「启动时、还没开始服务」这一刻能真正删掉。视频已经删了、只剩机标的键就靠这个清。
STATE_DROP_FILE = os.path.join(ROOT, '_exp', 'state_drop.txt')


def apply_state_drop(state):
    """按一次性名单删 state 键，返回被删的键。"""
    try:
        with open(STATE_DROP_FILE, encoding='utf-8') as f:
            pats = [x.strip() for x in f if x.strip() and not x.strip().startswith('#')]
    except OSError:
        return []
    if not pats:
        return []
    dead = []
    for k in list(state.keys()):
        if str(k).startswith('__') or not isinstance(state[k], dict):
            continue
        low = str(k).lower()
        if any(low.endswith(p.lower()) for p in pats):
            dead.append(k)
            state.pop(k, None)
    try:
        os.remove(STATE_DROP_FILE)
    except OSError:
        pass
    return dead


BACKUP_LOCK = threading.Lock()
BACKUP_EVERY = 300.0          # 最多每 5 分钟留一份历史快照
BACKUP_KEEP = 60              # 约 5 小时
_last_backup_at = 0.0


def backup_state_file(force=False):
    """在覆盖状态文件前留一份快照，防止一次误写把人工数据永久覆盖。

    二期（A2）：快照改写到**当前项目的** `bak/state_backups/`，并且只留本项目轨道
    那几条会话信息 —— 程序目录里不再新增任何项目数据。没有打开项目就不备份。
    """
    global _last_backup_at
    with BACKUP_LOCK:
        now = time.time()
        if not force and now - _last_backup_at < BACKUP_EVERY:
            return
        if not os.path.exists(STATE_FILE):
            return
        root = project_dir()
        if not root:
            return
        try:
            keys = {os.path.normcase(os.path.abspath(q))
                    for q in project_track_paths() if q}
            if not keys:
                return
            with open(STATE_FILE, encoding='utf-8') as f:
                j = json.load(f)
            body = {}
            for k, v in (j or {}).items():
                if k.startswith('__') or not isinstance(v, dict):
                    continue
                try:
                    kn = os.path.normcase(os.path.abspath(k))
                except (OSError, ValueError):
                    continue
                if kn in keys:
                    body[k] = v
            if not body:
                return
            d = os.path.join(root, 'bak', 'state_backups')
            os.makedirs(d, exist_ok=True)
            stamp = time.strftime('%Y%m%d-%H%M%S', time.localtime(now))
            dest = os.path.join(d, 'app_state-%s.json' % stamp)
            if not os.path.exists(dest):
                with open(dest, 'w', encoding='utf-8') as f:
                    json.dump(body, f, ensure_ascii=False, default=float)
            _last_backup_at = now
            old = sorted(glob.glob(os.path.join(d, 'app_state-*.json')))
            for path in old[:-BACKUP_KEEP]:
                try:
                    os.remove(path)
                except OSError:
                    pass
        except Exception as e:
            glog('[状态备份] %s' % e)


def manual_drop_blocked(cur, new, force=False):
    """人标数量骤降通常意味着前端拿错状态或误操作。

    允许逐条减少，但拒绝「一次掉到不足一半」的写入；
    确实要清空时显式传 force=true（或 force_keys=['manual']）。
    原来是「不足 1/4」，2026-11-29 收紧到一半：实测旧页面（自己手里只有 34 拍）
    一次就能把服务端 105 拍覆盖成 34 拍，四分之一的门槛拦不住这种「少一半多」。
    """
    if force:
        return False
    old_n, new_n = len(cur or []), len(new or [])
    return old_n >= 8 and new_n < max(2, old_n // 2)


def hits_drop_blocked(cur, new, force=False):
    """击球标记同样防止被旧页面整批覆盖（阈值同 manual_drop_blocked：不足一半就拦）。"""
    if force:
        return False
    old_n, new_n = len(cur or []), len(new or [])
    return old_n >= 20 and new_n < max(2, old_n // 2)


def landings_drop_blocked(cur, new, force=False):
    """球落标记同样防止被旧页面整批覆盖。"""
    if force:
        return False
    old_n, new_n = len(cur or []), len(new or [])
    return old_n >= 20 and new_n < max(2, old_n // 2)


def audible_drop_blocked(cur, new, force=False):
    """「人标可闻击球」同样防止被旧页面整批覆盖（阈值同上）。

    注意：这套路易被旧页面整批清空——旧页面手里没有 hits_audible 这个字段，
    它的 saveManual 不带这个 key，所以服务端不会误写（只写请求里有的 key）。
    """
    if force:
        return False
    old_n, new_n = len(cur or []), len(new or [])
    return old_n >= 20 and new_n < max(2, old_n // 2)


def save_state():
    backup_state_file()
    # 先算「哪些视频归属项目」（不嵌套 PROJ_LOCK 与 STATE_LOCK，避免锁序问题）
    _pk = _proj_key_set()
    with SAVE_LOCK:
        with STATE_LOCK:
            # ★ 归属项目的视频：标注不落 app_state（项目文件是唯一主人），见 _PROJ_STRIP
            data = json.dumps(_disk_view(STATE, _pk), ensure_ascii=False, default=float)
        tmp = STATE_FILE + '.tmp'
        for _ in range(6):
            try:
                with open(tmp, 'w', encoding='utf-8') as f:
                    f.write(data)
                os.replace(tmp, STATE_FILE)
                break
            except Exception:
                time.sleep(0.05)


def key_of(path):
    return os.path.normcase(os.path.abspath(path))


def flush_state(path=''):
    """落盘状态，并且「这条视频就是当前项目主视频」时把项目文件一起写。

    机标作业（rally_stream）用它。原因：归属项目的视频，标注在写 app_state 时会被剥掉
    （§46「数据只有一个主人」），机标结果只落 STATE 就等于没落盘 —— 项目文件里还是旧的。
    ★ 不能把这一步塞进 save_state() 本身：打开项目时 project_apply 会 save_state，
      那时核对结果（frozen）还没填，提前写项目文件会把「对不上」的坏记录自动盖掉（§5）。
    """
    save_state()
    if path and project_owns(path):
        ok, _dest, err = project_write()
        if not ok:
            glog('[项目] 机标结果没能写进项目文件：%s' % err)


# ---------------- 时间基（2026-12-08 统一为「时间轴时间」） ----------------
# state / 项目文件里的**标注时间**一律是时间轴时间（= 项目时间），不再是第一视频
# 本地时间。视频内容（缩略图 / 频谱 / 姿态 / 场地标定）仍按各轨自己的本地时间。
# 机标作业内部仍在视频本地时间上跑（要跟解码对齐），只在读写 state 的边界换算。
TIMEBASE = 'timeline'
# 时间字段分类（迁移与机标发布共用）
TL_SCALAR = ('time', 'detectedUntil')
TL_NUMS = ('hits', 'neg_hits', 'hits_audible', 'landings', 'vhit_manual',
           'shoe_cont', 'shoe_burst', 'footstep',
           'auto_lands', 'auto_shoe_cont', 'auto_shoe_burst', 'auto_footstep')
TL_RANGES = ('manual', 'coverage', 'coverage_motion', 'coverage_seg')
TL_HITSCORE = ('auto_hits',)          # [[t, score], ...]
TL_EVENTS = ('man_events',)           # [{'t': ...}, ...]
TL_SPANS = ('auto',)                  # [{'start','end','duration',...}, ...]


def tl_off(path):
    """主视频（第一轨）在时间轴上的偏移：时间轴时间 = 该视频本地时间 + 它。"""
    if not path:
        return 0.0
    st = get_state(path)
    trs = st.get('tracks') or []
    if not trs:
        return 0.0
    try:
        return float(trs[0].get('offset') or 0.0)
    except (TypeError, ValueError, AttributeError):
        return 0.0


def shift_timeline(st, off):
    """把 st 里的标注时间整体平移 off 秒（就地）。用于老数据（第一视频时间）升级。

    off = 主轨 offset；平移后即「时间轴时间」。off == 0 时是恒等操作。
    """
    if not off:
        return 0
    n = 0

    def bump(x):
        return round(float(x) + off, 3)

    for k in TL_SCALAR:
        v = st.get(k)
        if isinstance(v, (int, float)):
            st[k] = bump(v)
            n += 1
    for k in TL_NUMS:
        arr = st.get(k)
        if isinstance(arr, list):
            out = []
            for x in arr:
                try:
                    out.append(bump(x))
                except (TypeError, ValueError):
                    continue
            st[k] = out
            n += len(out)
    for k in TL_RANGES:
        arr = st.get(k)
        if isinstance(arr, list):
            out = []
            for r in arr:
                try:
                    out.append([bump(r[0]), bump(r[1])])
                except (TypeError, ValueError, IndexError):
                    continue
            st[k] = out
            n += len(out)
    for k in TL_HITSCORE:
        arr = st.get(k)
        if isinstance(arr, list):
            out = []
            for r in arr:
                try:
                    out.append([bump(r[0])] + list(r[1:]))
                except (TypeError, ValueError, IndexError):
                    continue
            st[k] = out
            n += len(out)
    for k in TL_EVENTS:
        arr = st.get(k)
        if isinstance(arr, list):
            out = []
            for e in arr:
                if isinstance(e, dict) and 't' in e:
                    e = dict(e)
                    try:
                        e['t'] = bump(e['t'])
                    except (TypeError, ValueError):
                        continue
                out.append(e)
            st[k] = out
            n += len(out)
    for k in TL_SPANS:
        arr = st.get(k)
        if isinstance(arr, list):
            out = []
            for g in arr:
                if isinstance(g, dict):
                    g = dict(g)
                    for f in ('start', 'end'):
                        if f in g:
                            try:
                                g[f] = bump(g[f])
                            except (TypeError, ValueError):
                                pass
                out.append(g)
            st[k] = out
            n += len(out)
    # 机标回合的最终版是缓存：时间基变了必须让它重算
    st['auto_final'] = []
    st.pop('auto_final_stamp', None)
    return n


def ensure_timebase(st):
    """state 条目升级到时间轴时间基（幂等）。返回 True = 这次做了迁移。"""
    if st.get('_timebase') == TIMEBASE:
        return False
    trs = st.get('tracks') or []
    try:
        off = float(trs[0].get('offset') or 0.0) if trs else 0.0
    except (TypeError, ValueError, AttributeError):
        off = 0.0
    shift_timeline(st, off)
    st['_timebase'] = TIMEBASE
    return True


# ---------------- 项目文件 ----------------
# 一个「项目」= 一个 JSON 文件（后缀 .tnproj.json），里面装下整份工作现场：
#   name    项目名（显示在标题栏）
#   main    主视频路径（第一条视频轨道）
#   tracks  视频轨道表 —— 每条轨道指向哪个文件、与时间轴的偏移 offset、勾选/静音
#   ui      界面上所有开关（checkbox / 下拉框）、速度、音量、当前列表、当前条目
#   annot   人标数据 + 机标数据（与 app_state 里的同名字段一一对应）
# 项目打开期间，前端每次保存状态都会顺手把项目文件写一遍（节流 1 s），
# 所以标注是「随标随存」，不依赖用户记得点保存。
PROJECT = {'path': '', 'name': '', 'main': '', 'ui': {}, 'created': '',
           'dirty': False, 'saved_at': 0.0, 'readonly': False,
           # 打开项目时「对不上」的那些记录值：保存时原样留着，不拿重算结果覆盖（§5）
           'frozen': None}
PROJ_LOCK = threading.Lock()
PROJECT_FMT = 'tracknet-project'
PROJECT_VER = 2          # 2 = 标注时间基改成「时间轴时间」（1 = 第一视频本地时间）
PROJECT_EXT = '.tnproj.json'
# 哪些状态字段属于「项目数据」：逐字段抄进项目文件的 annot 里
ANNOT_FIELDS = (
    'time', 'viewStart', 'viewSpan',
    'manual', 'hits', 'neg_hits', 'hits_audible', 'landings', 'man_events',
    'shoe_cont', 'shoe_burst', 'footstep', 'vhit_manual',
    'auto', 'auto_hits', 'auto_lands', 'auto_shoe_cont', 'auto_shoe_burst', 'auto_footstep',
    'detectedUntil', 'coverage', 'coverage_motion', 'coverage_seg', 'court')
# 删掉第一轨、第二轨接替成为主视频时，哪些字段要跟着搬过去（2026-12-08 用户要求）。
# 只搬「人标 + 时间轴现场」：它们存的是时间轴时间，跟谁当主视频无关。
# 机标（auto / coverage / detectedUntil…）是那条视频自己的声音和画面算出来的，
# 留在原视频的状态条目里（没删），新主视频从头扫 —— 否则两条机位的机标会混在一起。
CARRY_ON_MAIN_SWITCH = (
    'time', 'viewStart', 'viewSpan',
    'manual', 'hits', 'neg_hits', 'hits_audible', 'landings', 'man_events',
    'shoe_cont', 'shoe_burst', 'footstep', 'vhit_manual')


# ---------------- 项目数据指纹与 assets（《项目管理任务书》一期） ----------------
# 一个项目 = 一份 .tnproj.json + 一个同名文件夹。一期只做两件事：
#   ① 给每条视频轨道算指纹 fp，写进项目文件；
#   ② 把项目用到的每份数据登记进 assets（路径 + 身份），打开时核对一遍。
# ★ 一期不搬任何文件：assets 里的 src 是数据「现在」在程序目录的位置，
#   path 是「将来」搬进项目文件夹的位置（按 §4.2 命名）。二期起读取先找 path、
#   找不到再退回 src —— 那一段现在还没接，读的文件和以前一模一样。
FP_HEAD = 1 << 20                  # 指纹只吃前 1 MB
_VID_FP = {}                       # normcase(路径) -> (字节数, 修改时间, 指纹)
_VID_FP_LOCK = threading.Lock()
ASSET_OWNER_DEFAULT = 'annot'      # 查不到归属的默认归实验项目 annot（§2）
PROJECT_MAX_BYTES = 1 << 20        # 项目文件超过 1 MB 说明有大块数据混进来了（§3）
_BIG_WARNED = set()                # 已经报过「项目文件过大」的路径（只报一次）


def video_fp(path):
    """视频指纹 {'size': 字节数, 'hash': 前 1 MB 的 sha1}；文件不在返回 None。

    不用修改时间做指纹：拷到另一台机器上它常会变（§1）。改文件名、改路径都不影响，
    只有内容换了才会变 —— 这正是「路径没变、文件被换过」要发现的那件事。
    """
    if not path:
        return None
    p = key_of(path)
    try:
        st = os.stat(p)
    except OSError:
        return None
    with _VID_FP_LOCK:
        hit = _VID_FP.get(p)
        if hit and hit[0] == int(st.st_size) and hit[1] == int(st.st_mtime):
            return dict(hit[2])
    h = hashlib.sha1()
    try:
        with open(p, 'rb') as f:
            h.update(f.read(FP_HEAD))
    except OSError:
        return None
    fp = {'size': int(st.st_size), 'hash': h.hexdigest()}
    with _VID_FP_LOCK:
        _VID_FP[p] = (int(st.st_size), int(st.st_mtime), fp)
    return dict(fp)


def fp_short(fp, n=8):
    """指纹前 8 位十六进制：文件名里用它（§4.4）；完整指纹写进 assets / tracks[].fp。"""
    return str((fp or {}).get('hash') or '')[:n]


def _rel_root(f):
    """程序目录里的文件写成相对路径 —— 项目文件里不能出现 P:\\tracknet，换机器就失效。"""
    try:
        rel = os.path.relpath(os.path.abspath(f), ROOT)
    except ValueError:
        return os.path.abspath(f).replace(os.sep, '/')
    if rel.startswith('..'):
        return os.path.abspath(f).replace(os.sep, '/')
    return rel.replace(os.sep, '/')


def _abs_asset(src):
    """assets 里的 src（相对程序目录）→ 绝对路径。"""
    src = str(src or '')
    if not src:
        return ''
    return src if os.path.isabs(src) else os.path.join(ROOT, src.replace('/', os.sep))


def _stat_id(f):
    """(字节数, 修改时间秒)；文件不在返回 None。"""
    try:
        st = os.stat(f)
    except OSError:
        return None
    return int(st.st_size), int(st.st_mtime)


def _asset(kind, path, src, variant, owner, fp, extra=None, stat_from=None):
    """生成一条 assets 记录（§3 的六个字段 + 核对要用的字节数/修改时间 + 一期实际位置）。

    stat_from：字节数/修改时间按哪个文件算。二期数据可能已经住进项目文件夹，
      `src` 仍记老位置（它是「这堆数据原来在哪」的线索，映射也靠它），
      但 `bytes`/`mtime` 必须是**实际会拿去用的那一份**，否则一打开就误报「被改过」。
    """
    e = {'kind': kind, 'path': path.replace(os.sep, '/'),
         'fp': str((fp or {}).get('hash') or ''), 'variant': variant,
         'generated': '', 'owner': owner, 'src': _rel_root(src)}
    sid = _stat_id(stat_from or src)
    if sid:
        e['bytes'], e['mtime'] = sid
        e['generated'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(sid[1]))
    else:
        e['bytes'], e['mtime'] = 0, 0
    if extra:
        e.update(extra)
    return e


# ---------------- 二期：项目文件夹优先（§7 老项目行为不变） ----------------
# 一个项目的数据将来住在「与项目文件同名同级的目录」里（§4.1）。二期**不改任何文件位置**，
# 只把「读」改成：项目文件夹里有那份数据就用它，没有就退回程序目录的老位置。
# 老项目（没有项目文件夹）一个字节都不受影响，行为与一期完全相同。
PROJ_MAP = {}          # normcase(老位置绝对路径) → 项目文件夹里的绝对路径（文件或目录）
PROJ_MAP_ROOT = ''     # 建表那次的项目文件夹；没有就是 ''


def project_dir(path=None):
    """项目文件夹：与项目文件同名同级（`annot.tnproj.json` → `annot.tnproj/`，§4.1）。"""
    if path is None:
        with PROJ_LOCK:
            path = PROJECT['path']
    path = str(path or '')
    if not path:
        return ''
    return os.path.splitext(os.path.abspath(path))[0]


class ProjectDataError(RuntimeError):
    """项目数据定位失败：没有项目、算不出指纹、或类别/变体名不合法。"""


def proj_data_file(kind, fp, variant='', ext='', name=''):
    """二期统一定位器（§8.1）：项目文件 + 视频指纹 + 类别 + 变体 → 项目文件夹里的绝对路径。

    ★ 只解析项目文件夹，**绝不退回程序目录**。没有项目 / 没有指纹 / 名字非法时抛
    ProjectDataError —— 调用方要么提示用户、要么跳过，不允许静默写到老位置。
    """
    root = project_dir()
    if not root:
        raise ProjectDataError('还没有打开项目：项目数据必须在项目文件夹里')
    if not fp:
        raise ProjectDataError('算不出视频指纹（%s），无法定位项目数据' % kind)
    k8 = fp_short(fp)
    v = str(variant or '')
    if v and not re.fullmatch(r'[A-Za-z0-9_]{1,40}', v):
        raise ProjectDataError('变体名不合法：%r' % variant)
    n = str(name or '')
    if n and ('/' in n or '\\' in n or n.startswith('.')):
        raise ProjectDataError('文件名不合法：%r' % name)
    if kind == 'signal':
        rel = 'sig/signal_v%s.json' % k8
    elif kind == 'vhit':
        rel = 'sig/vhit_v%s.json' % k8
    elif kind == 'ground':
        rel = 'sig/ground_v%s.json' % k8
    elif kind == 'spec':
        rel = 'sig/spec_v%s.%s' % (k8, ext)
    elif kind == 'pose_scan':
        rel = 'sig/posescan_v%s.json' % k8
    elif kind == 'pose_tracks':
        rel = 'pose/pose_tracks_v%s_%s.json' % (k8, v)
    elif kind == 'idlabel_thumbs':
        rel = 'thumbs/thumbs_v%s_%s' % (k8, v)
    elif kind == 'identity_labels':
        rel = 'cache/identity_labels_v%s_%s.json' % (k8, v)
    elif kind == 'slow':
        rel = 'cache/slow_v%s_%s' % (k8, n)
    elif kind == 'proxy':
        rel = 'cache/proxy_v%s.mp4' % k8
    elif kind == 'thumb':
        rel = 'cache/thumb_v%s_%s.jpg' % (k8, n)
    elif kind == 'friend_hits':
        rel = 'sig/friend_hits_v%s.json' % k8
    elif kind == 'friend_rally':
        rel = 'sig/friend_rally_v%s_%s' % (k8, n)
    elif kind == 'chroma':
        rel = 'cache/%s' % n
    elif kind == 'model':
        rel = 'model/%s' % n
    else:
        raise ProjectDataError('未知数据类别：%s' % kind)
    return os.path.join(root, rel.replace('/', os.sep))


def _main_path():
    with PROJ_LOCK:
        return PROJECT['main'] or ''


def _locate(kind, path=None, variant='', ext='', name=''):
    """定位器的安全包装：读/写路径都走这里；定位失败只记日志并返回 ''。

    写盘前仍由接口层保证「必须有项目」，所以返回 '' 不会被静默写回老位置。
    """
    try:
        fp = video_fp(path or _main_path())
        return proj_data_file(kind, fp, variant=variant, ext=ext, name=name)
    except ProjectDataError as e:
        glog('[项目数据] %s' % e)
        return ''


def proj_map_build(path=None, assets=None):
    """按项目文件里的 `assets` 建「老位置 → 项目文件夹」映射。

    只登记项目文件夹里**真的存在**的那一份（§7：找不到退回老位置）。
    缩略图那条的 `src` 指的是目录里的 `index.json`，所以按整个目录登记。
    """
    global PROJ_MAP, PROJ_MAP_ROOT
    root = project_dir(path)
    m = {}
    if root and os.path.isdir(root):
        for e in (assets or []):
            if not isinstance(e, dict):
                continue
            src = str(e.get('src') or '')
            rel = str(e.get('path') or '')
            if not src or not rel:
                continue
            dst = os.path.join(root, rel.replace('/', os.sep))
            if str(e.get('kind') or '') == 'thumbs':
                # src 指的是缩略图目录里的 index.json（历史写法也有一份写目录）：
                # 落到目录再登记。★ 只认 `idlabel_*` 目录 —— 万一 src 写错成 `sig/index.json`，
                # 按 dirname 会把整个 sig/ 映射过去，那就把别的数据也换了地方。
                s = _abs_asset(src)
                if os.path.basename(s).lower().endswith('.json'):
                    s = os.path.dirname(s)
                if s and os.path.basename(s).startswith('idlabel_') and os.path.isdir(dst):
                    m[os.path.normcase(s)] = dst
            elif os.path.isfile(dst):
                s = _abs_asset(src)
                if s:
                    m[os.path.normcase(s)] = dst
    PROJ_MAP, PROJ_MAP_ROOT = m, (root if m else '')
    return m


def use_proj(p):
    """老位置 URL → 项目文件夹里的那份；**没有映射就返回 ''**，绝不退回老位置。

    只用于静态读取（`/sig/...`、`/labels/...`）。写盘路径一律走 proj_data_file()。
    """
    if not p:
        return ''
    m = PROJ_MAP
    if not m:
        return ''
    key = os.path.normcase(os.path.abspath(p))
    hit = m.get(key)
    if hit and os.path.exists(hit):
        return hit
    for k, v in m.items():          # 目录映射（缩略图）：替换前缀
        if key.startswith(k + os.sep) and os.path.isdir(v):
            q = os.path.join(v, key[len(k) + 1:])
            return q if os.path.exists(q) else ''
    return ''


def asset_real(src_abs, plan_rel=None):
    """这条数据现在真正该用哪一份：项目文件夹里有就用它，否则退回老位置（§5 / §7）。

    ★ 不依赖 PROJ_MAP：打开老项目**第一次**（项目文件里还没有 assets、表是空的）
      也要能认出项目文件夹里那份 —— 否则自动补写会把老位置的字节数记进去，
      下次打开映射生效、读的却是新位置那份，一上来就误报「被改过」。
    """
    if plan_rel:
        root = project_dir()
        if root:
            d = os.path.join(root, str(plan_rel).replace('/', os.sep))
            if os.path.exists(d):
                return d
    # 二期：老位置回退已删除（§8.2）。项目文件夹里没有就是没有，由调用方报缺失。
    return ''


def proj_subdir(sub):
    """项目文件夹里的子目录（`pose` / `thumbs` / `sig` / `model` / `cache`）；没有返回 ''。"""
    root = PROJ_MAP_ROOT
    if not root:
        return ''
    d = os.path.join(root, sub)
    return d if os.path.isdir(d) else ''


def pose_variants(fp8=None):
    """这条视频的轨迹有哪些变体（`pose_tracks_<变体>.json`）。

    二期：项目文件夹的 `pose/` 也扫一遍（命名 `pose_tracks_v<指纹前8位>_<变体>.json`，§4.2）。
    给了 fp8 就只要这一版视频的 —— 同一个项目里换过视频时，旧指纹的轨迹不算。
    """
    out = []
    # 二期：不再扫老位置 sig/（§8.5）—— 那里残留的轨迹会被当成当前项目的。
    # ★ 按 project_dir() 直接算，不用 proj_subdir()：后者靠映射表，表为空（项目文件里
    #   还没有 assets、或数据刚搬进去还没重建表）时看不到项目文件夹里的 pose/。
    d = os.path.join(project_dir(), 'pose') if project_dir() else ''
    if d and os.path.isdir(d):
        try:
            fns = sorted(os.listdir(d))
        except OSError:
            fns = []
        for fn in fns:
            m = re.fullmatch(r'pose_tracks_v([0-9a-f]{8})_([A-Za-z0-9_]{1,40})\.json', fn)
            if m and (not fp8 or m.group(1) == fp8) and m.group(2) not in out:
                out.append(m.group(2))
    return out


def _signal_assets(path, owner, track=0, fp=None):
    """按视频指纹取名的信号缓存（signal / vhit / ground / spec / 慢放音频）。

    track = 第几轨（0 是主视频）。同一份视频被两条轨道引用时指纹相同 ⇒ 计划位置同名、
    数据共用一份（§4.2），所以命名里不带轨号。
    fp 给了就用它（打开项目时「对不上」的那条要按记录值走，不能重算）。
    二期起只扫项目文件夹（proj_data_file），不再看程序目录。
    """
    fp = fp or video_fp(path)
    if not fp:
        return []
    k8 = fp_short(fp)
    k16 = hashlib.sha1(key_of(path).encode()).hexdigest()[:16]
    out = []
    for kind, ext in (('signal', 'json'), ('vhit', 'json'), ('ground', 'json')):
        try:
            real = proj_data_file(kind, fp)
        except ProjectDataError as e:
            glog('[项目数据] %s' % e)
            real = ''
        if os.path.isfile(real):
            out.append(_asset(kind, 'sig/%s_v%s.%s' % (kind, k8, ext),
                              os.path.join(SIGNAL_DIR, '%s_%s.%s' % (kind, k16, ext)),
                              '', owner, fp, {'track': track}, stat_from=real))
    for ext in ('png', 'json', 'npz'):
        try:
            real = proj_data_file('spec', fp, ext=ext)
        except ProjectDataError as e:
            glog('[项目数据] %s' % e)
            real = ''
        if os.path.isfile(real):
            out.append(_asset('spec', 'sig/spec_v%s.%s' % (k8, ext),
                              os.path.join(SIGNAL_DIR, 'spec_%s.%s' % (k16, ext)),
                              '', owner, fp, {'track': track}, stat_from=real))
    pd0 = project_dir()
    dcache = os.path.join(pd0, 'cache') if pd0 else ''
    if dcache and os.path.isdir(dcache):
        for fn in sorted(os.listdir(dcache)):
            if not (fn.startswith('slow_v%s_' % k8) and fn.endswith('.m4a')):
                continue
            rest = fn[len('slow_v%s_' % k8):]
            out.append(_asset('slow', 'cache/%s' % fn,
                              os.path.join(CACHE_DIR, 'slow_%s_%s' % (k16, rest)),
                              '', owner, fp, {'track': track},
                              stat_from=os.path.join(dcache, fn)))
    return out


def asset_registry(main, owner='', others=(), fp=None):
    """这个项目现在用到的数据文件清单（一期只登记，不搬家）。

    每一项：
      kind      类别 pose / thumbs / model / stat / signal / vhit / ground / spec / slow / idlabel
      path      项目文件夹里的计划位置，按 §4.2「<类别>_v<指纹前 8 位>_<变体>.<后缀>」
      fp        本项目视频的完整指纹（用来核对「这份数据确实是这条视频的」）
      variant   变体名（不区分的留空）
      generated 这份数据的生成时间（= 文件修改时间）
      owner     归属项目
      src       一期实际位置（程序目录内相对路径）；二期搬完这里就换成 path
      bytes/mtime  文件字节数与修改时间（§5 核对轨迹文件就是比这两个）
    fp 参数：打开项目时「对不上」的那条按记录值传进来，不重算（§5）。
    """
    if not main:
        return []
    fp = fp or video_fp(main)
    if not fp:                      # 指纹算不出（视频不在）⇒ 它的数据一律不加载（§4.4）
        return []
    k8 = fp_short(fp)
    owner = owner or ASSET_OWNER_DEFAULT
    # 二期：assets 只登记项目文件夹里真实存在的那一份，不再扫程序目录（§8.2）。
    pdir = project_dir()
    if not pdir:
        return []
    dcache = os.path.join(pdir, 'cache')
    try:
        cfs = sorted(os.listdir(dcache)) if os.path.isdir(dcache) else []
    except OSError:
        cfs = []
    out = []
    for v in pose_variants(k8):
        pplan = 'pose/pose_tracks_v%s_%s.json' % (k8, v)
        real = os.path.join(pdir, pplan.replace('/', os.sep))
        if not os.path.isfile(real):
            continue
        out.append(_asset('pose', pplan,
                          os.path.join(SIGNAL_DIR, 'pose_tracks_%s.json' % v),
                          v, owner, fp, stat_from=real))
        # 缩略图：目录名后缀必须就是变体名 —— idlabel_ylp640_256_prev45 那种留档目录不登记（§11）
        tplan = 'thumbs/thumbs_v%s_%s' % (k8, v)
        dreal = os.path.join(pdir, tplan.replace('/', os.sep))
        mf, tf = os.path.join(dreal, 'meta.json'), os.path.join(dreal, 'index.json')
        if os.path.isfile(mf) and os.path.isfile(tf):
            try:
                with open(mf, encoding='utf-8') as fh:
                    meta = json.load(fh)
            except (OSError, ValueError):
                meta = {}
            if str(meta.get('variant') or '') == v:
                sid = _stat_id(tf)
                out.append(_asset('thumbs', tplan,
                                  os.path.join(SIGNAL_DIR, 'idlabel_%s' % v, 'index.json'),
                                  v, owner, fp,
                                  {'n_files': int(meta.get('n_files') or 0),
                                   'index_bytes': sid[0] if sid else 0,
                                   'thumb_src_bytes': int(meta.get('src_bytes') or 0),
                                   'thumb_src_mtime': int(meta.get('src_mtime') or 0),
                                   'thumb_src_n_ids': int(meta.get('src_n_ids') or 0),
                                   'thumb_src_n_det': int(meta.get('src_n_det') or 0)},
                                  stat_from=tf))
        lplan = 'cache/identity_labels_v%s_%s.json' % (k8, v)
        lf = os.path.join(pdir, lplan.replace('/', os.sep))
        if os.path.isfile(lf):
            out.append(_asset('idlabel', lplan,
                              os.path.join(IDLABEL_DIR, 'identity_labels_%s.json' % v),
                              v, owner, fp, stat_from=lf))
        # 色度 / 分割 / 聚合统计：能查到归属的归本项目，进 cache/（可重算）
        for fn in cfs:
            if fn.startswith('chroma_') and fn.endswith(('_%s.npz' % v, '_%s.json' % v)) \
                    and fn != 'chroma_idlab_model.json':
                out.append(_asset('stat', 'cache/%s' % fn,
                                  os.path.join(SIGNAL_DIR, fn), v, owner, fp,
                                  stat_from=os.path.join(dcache, fn)))
    mplan = 'model/chroma_idlab_model.json'
    mreal = os.path.join(pdir, mplan.replace('/', os.sep))
    if os.path.isfile(mreal):
        out.append(_asset('model', mplan,
                          os.path.join(SIGNAL_DIR, 'chroma_idlab_model.json'),
                          '', owner, fp, stat_from=mreal))
    out.extend(_signal_assets(main, owner, 0, fp))
    # 副轨（多机位）的数据也归这个项目：各自按自己的指纹登记
    for i, p in enumerate(others or ()):
        if p and os.path.normcase(os.path.abspath(p)) != os.path.normcase(os.path.abspath(main)):
            out.extend(_signal_assets(p, owner, i + 1))
    return out


ASSET_NAMES = {'pose': '人形轨迹', 'thumbs': '人物缩略图', 'model': '身份判定模型',
               'stat': '色度/分割统计缓存', 'signal': '击球声与运动量', 'vhit': '击球画面',
               'ground': '场地活动', 'spec': '声音频谱', 'slow': '慢放音频',
               'idlabel': '身份标注活文件'}


def _asset_key(e):
    """assets 记录的身份键：类别 + 一期实际位置（同一份数据换过名也不会撞）。"""
    return '%s|%s' % (str((e or {}).get('kind') or ''), str((e or {}).get('src') or ''))


def assets_check(tracks, assets):
    """核对 §5 那三样：视频指纹、轨迹文件字节数与修改时间、缩略图 meta 的来源。

    ★ 只判断、只报告，绝不重算覆盖（§5）。返回 {'ok': bool, 'items': [...]}，
      items 每一条都写清「哪一项不对、记录值多少、现在多少」，前端照着念即可。
    """
    items = []

    # ① 视频指纹：路径没变、文件被换过（或视频不在）
    for i, tr in enumerate(tracks or []):
        if not isinstance(tr, dict):
            continue
        rec = str(tr.get('fp') or '')
        p = str(tr.get('path') or '')
        if not rec:
            continue                # 老项目没记过指纹：不算「对不上」，补一次就记上了
        cur = video_fp(p)
        if not cur:
            items.append({'what': 'video', 'level': 'bad', 'track': i, 'path': p,
                          'recorded': rec[:8], 'current': '', 'rec': rec,
                          'msg': '第 %d 轨的视频文件找不到，这条视频的指纹没法核对' % (i + 1)})
        elif cur['hash'] != rec:
            items.append({'what': 'video', 'level': 'bad', 'track': i, 'path': p,
                          'recorded': rec[:8],
                          'current': cur['hash'][:8], 'rec': rec,
                          'msg': '第 %d 轨的视频文件和项目记录的不是同一个（记录 %s，现在 %s，%d 字节）'
                                 % (i + 1, rec[:8], cur['hash'][:8], cur['size'])})

    # ② 数据文件：在不在、字节数/修改时间动没动、缩略图是不是从这一版轨迹裁的
    for e in (assets or []):
        if not isinstance(e, dict):
            continue
        kind = str(e.get('kind') or '')
        name = ASSET_NAMES.get(kind, kind or '数据')
        # 二期：只核对项目文件夹里那一份（老位置回退已删除）。
        # 用 asset_real 而不是 use_proj：刚补写完 assets 那次映射表还是空的，
        # 靠 plan 直接找才不会把老位置的字节数当成「现在」，一上来就误报。
        f = asset_real(_abs_asset(e.get('src')), e.get('path'))
        # 缩略图那条记的是整个目录：核对看里面的 index.json（字节数/修改时间都在它上面）
        if kind == 'thumbs' and f and os.path.isdir(f):
            f = os.path.join(f, 'index.json')
        if not f or not os.path.isfile(f):
            items.append({'what': 'asset', 'level': 'bad', 'kind': kind, 'name': name,
                          'path': str(e.get('path') or e.get('src') or ''),
                          'recorded': str(e.get('bytes') or ''), 'current': '',
                          'rec': dict(e),
                          'msg': '%s缺失：%s（项目文件夹里没有，请先收拢或重新计算）'
                                 % (name, e.get('path') or e.get('src') or '(路径空)')})
            continue
        sid = _stat_id(f)
        rb, rm = int(e.get('bytes') or 0), int(e.get('mtime') or 0)
        if rb and sid[0] != rb:
            items.append({'what': 'asset', 'level': 'bad', 'kind': kind, 'name': name,
                          'path': str(e.get('path') or e.get('src') or ''),
                          'recorded': '%d 字节' % rb, 'current': '%d 字节' % sid[0],
                          'rec': dict(e),
                          'msg': '%s被改过：%s（记录 %d 字节，现在 %d 字节）'
                                 % (name, e.get('path') or e.get('src'), rb, sid[0])})
        elif rm and sid[1] != rm:
            items.append({'what': 'asset', 'level': 'info', 'kind': kind, 'name': name,
                          'path': str(e.get('src') or ''),
                          'recorded': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(rm)),
                          'current': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(sid[1])),
                          'msg': '%s重写过一遍（字节数没变，修改时间 %s → %s）'
                                 % (name, time.strftime('%H:%M:%S', time.localtime(rm)),
                                    time.strftime('%H:%M:%S', time.localtime(sid[1])))})
        if kind == 'thumbs':
            v = str(e.get('variant') or '')
            pplan = 'pose/pose_tracks_v%s_%s.json' % (str(e.get('fp') or '')[:8], v)
            pf = asset_real(os.path.join(SIGNAL_DIR, 'pose_tracks_%s.json' % v), pplan)
            psid = _stat_id(pf)
            if psid:
                pb = int(e.get('thumb_src_bytes') or 0)
                pn = int(e.get('thumb_src_n_ids') or 0)
                # ★ 与 /api/idlabel/status 同一口径：**只看字节数**，mtime 只作参考。
                #   拷贝、触碰、或者页面用另一种写法（逗号后带空格）重写一遍，
                #   mtime/字节数会变而号一模一样 —— 2026-12-09 就因为按 mtime 判，
                #   误报「编号全变了，别标」，逼人白跑了一次缩略图重建。
                #   字节数不同时再比一次「号数」，号数一致就按同一版处理。
                if pb and psid[0] != pb:
                    ids = pose_track_ids(v)
                    same_ids = bool(ids) and bool(pn) and len(ids) == pn
                    if same_ids:
                        items.append({'what': 'asset', 'level': 'info', 'kind': kind,
                                      'name': name, 'path': str(e.get('src') or ''),
                                      'recorded': '%d 字节 / %d 号' % (pb, pn),
                                      'current': '%d 字节 / %d 号' % (psid[0], len(ids)),
                                      'msg': '缩略图索引和轨迹文件的字节数不同（%d → %d），'
                                             '但号数都是 %d、内容一致 —— 只是写法不同，按同一版处理'
                                             % (pb, psid[0], pn)})
                    else:
                        items.append({'what': 'asset', 'level': 'bad', 'kind': kind,
                                      'name': name, 'path': str(e.get('src') or ''),
                                      'recorded': '%d 字节 / %s 号' % (pb, pn or '?'),
                                      'current': '%d 字节 / %s 号'
                                                 % (psid[0], len(ids) if ids else '?'),
                                      'rec': dict(e),
                                      'msg': '缩略图不是从这一版轨迹裁的：pose_tracks_%s.json '
                                             '字节数 %d → %d、号数 %s → %s'
                                             '（要重跑 _t_idlabel_prep.py --force）'
                                             % (v, pb, psid[0], pn or '?',
                                                len(ids) if ids else '?')})
    bad = [x for x in items if x.get('level') == 'bad']
    return {'ok': not bad, 'items': items, 'bad': len(bad)}


def project_readonly(path):
    """这个项目文件是不是「只读」——只读项目一个字节都不落盘（§2 / §4.5）。

    Windows 上用文件属性位判断（云盘同步会把 os.chmod 的效果清掉，attrib +R 才稳）。
    """
    if not path or not os.path.isfile(path):
        return False
    try:
        if not os.access(path, os.W_OK):
            return True
    except OSError:
        pass
    if os.name == 'nt':
        try:
            import ctypes
            attrs = ctypes.windll.kernel32.GetFileAttributesW(str(path))
            if attrs not in (-1, 0xFFFFFFFF) and (int(attrs) & 0x1):
                return True
        except Exception:
            pass
    return False


# ---------------- 三期：收拢到项目文件夹（§7） ----------------
# 「收拢」= 把散在程序目录里的项目数据，按 §4.2 的命名搬进与项目文件同名同级的文件夹。
# 规矩：先出清单（文件数与体积），用户确认后才动（§7）；用移动不用复制（§7）；
# 动手前把项目文件写一份进 bak/（§7 / §6.7）；只读项目不做收拢（§7）。
#
# 只有缩略图这一步例外：45 号与 30 号两版的图混在一个目录里，重名的 2,380 张是两个项目
# 都要用的（§4.3）。共用 ⇒ 复制一份过去、原目录留着 —— 45 号那套还指着它们，
# §8 又禁止删那一堆「孤儿图」。所以缩略图是「能搬的搬、共用的复制、别人的不动」。
GATHER_SHARED_IDX = (
    # 只读项目（45 号那版）的缩略图索引：它引用的图，本项目只能复制不能搬走。
    # 这是「老位置」兜底：正常按项目文件所在目录现场找（见 _find_shared_indexes）。
    r'P:\guoxi\SynologyDrive\Desktop\人物标记\缩略图\45号索引_index.json',
)


def _find_shared_indexes(proj):
    """在项目文件旁边找「别的项目」的缩略图索引（形如 `45号索引_index.json`）。

    只翻四个位置：项目文件同目录、同目录/缩略图、同目录/人物标记、同目录/人物标记/缩略图。
    项目文件（连同备份文件夹）被挪到别处也照样找得到 —— 2026-12-09 把项目挪到
    `Desktop\\badminton` 时，写死的老路径失效，共用图判不出来，收拢会整项拒跑。
    配置里的老路径若还在，也算一份。返回可能有多份（多版留档都算）。
    """
    out, seen = [], set()

    def add(p):
        if p and os.path.isfile(p):
            k = os.path.normcase(os.path.abspath(p))
            if k not in seen:
                seen.add(k)
                out.append(p)

    base = os.path.dirname(os.path.abspath(proj)) if proj else ''
    if base:
        for rel in ('', '缩略图', '人物标记', os.path.join('人物标记', '缩略图')):
            d = os.path.join(base, rel) if rel else base
            if not os.path.isdir(d):
                continue
            try:
                fns = os.listdir(d)
            except OSError:
                continue
            for fn in fns:
                if fn.endswith('号索引_index.json'):
                    add(os.path.join(d, fn))
    for p in GATHER_SHARED_IDX:
        add(p)
    return out
GATHER_BAK_KEEP = 5                # bak/ 里留最近 5 版（§6.7）


def _human_bytes(n):
    n = float(n or 0)
    if n < 1024:
        return '%d B' % n
    if n < 1024 * 1024:
        return '%.1f KB' % (n / 1024.0)
    return '%.1f MB' % (n / 1048576.0)


def _thumb_index_names(path):
    """缩略图索引引用的图片名（`<帧>_<号>.jpg`）；读不了返回空集（按「不敢动」处理）。"""
    try:
        with open(path, encoding='utf-8') as f:
            ix = json.load(f)
    except (OSError, ValueError):
        return set()
    out = set()
    for k, fr in (ix.get('tracks') or {}).items():
        for f0 in (fr or []):
            try:
                out.add('%d_%s.jpg' % (int(float(f0)), int(k)))
            except (TypeError, ValueError):
                continue
    return out


def _gather_thumbs(name, rel, sdir, dst, shared):
    """缩略图那一行：搬多少张、复制多少张、留在原地多少张（只算，不动文件）。"""
    it = {'kind': 'thumbs', 'name': name, 'path': rel, 'src': _rel_root(sdir),
          'bytes': 0, 'files': 0, 'copy_files': 0, 'bytes_copy': 0,
          'stay_files': 0, 'action': 'move', 'msg': '', 'sample': []}
    real = asset_real(sdir, rel)          # 项目文件夹里已有这份就用它（二期规则）
    if os.path.normcase(os.path.abspath(real)) == os.path.normcase(os.path.abspath(dst)):
        it['action'] = 'already'
        it['msg'] = '已经在项目文件夹里'
        return it
    if not os.path.isdir(real):
        it['action'] = 'missing'
        it['msg'] = '缩略图目录不在，没什么可搬'
        return it
    names = _thumb_index_names(os.path.join(real, 'index.json'))
    if not names:
        it['action'] = 'hold'
        it['msg'] = '缩略图索引读不了，这一项不敢动'
        return it
    if not shared:
        it['action'] = 'hold'
        it['msg'] = ('找不到另一个项目的缩略图索引，分不清哪些图是共用的 —— '
                     '共用的只能复制、不能搬走（§4.3），这一项不敢动')
        return it
    try:
        disk = set(os.listdir(real))
    except OSError:
        disk = set()
    jpgs = {x for x in disk if x.lower().endswith('.jpg')}
    n_mv = n_cp = miss = 0
    b_mv = b_cp = 0
    for nm in names:
        if nm not in jpgs:
            miss += 1
            continue
        b = 0
        try:
            b = int(os.path.getsize(os.path.join(real, nm)))
        except OSError:
            pass
        if nm in shared:
            n_cp += 1
            b_cp += b
        else:
            n_mv += 1
            b_mv += b
            if len(it['sample']) < 6:
                it['sample'].append(nm)
    it['stay_files'] = max(0, len(jpgs) - n_mv - n_cp - miss)
    # 索引与 meta 跟着搬（它们就是这个目录的「登记表」）
    for nm in ('index.json', 'meta.json'):
        f2 = os.path.join(real, nm)
        if os.path.isfile(f2):
            n_mv += 1
            try:
                b_mv += int(os.path.getsize(f2))
            except OSError:
                pass
    it['files'], it['bytes'] = n_mv, b_mv
    it['copy_files'], it['bytes_copy'] = n_cp, b_cp
    it['action'] = 'split' if n_cp else 'move'
    it['msg'] = ('搬 %d 个（含索引），复制 %d 个（两个项目共用），留在原地 %d 个'
                 % (n_mv, n_cp, it['stay_files']))
    return it


def gather_plan(project=None, main=None, others=(), owner=''):
    """收拢清单（§7）：谁搬到哪、多少字节。**只算，不动任何文件。**

    缩略图一行代表 1.8 万张图，所以只给「搬多少 / 复制多少 / 留在原地多少」+ 几个示例名。
    plan_hash 是这份清单的指纹：执行时必须拿同一个值回来，防止「看的是旧清单、动的是新文件」。
    """
    with PROJ_LOCK:
        proj = str(project or PROJECT['path'])
        main = str(main or PROJECT['main'])
        if not owner:
            owner = recent_stem(proj) or ASSET_OWNER_DEFAULT
    pd = project_dir(proj)
    out = {'ok': False, 'items': [], 'n_move': 0, 'n_copy': 0, 'n_stay': 0,
           'bytes_move': 0, 'bytes_copy': 0, 'project_dir': pd, 'plan_hash': '',
           'error': '', 'missing': 0}
    if not proj:
        out['error'] = '还没有打开项目'
        return out
    if not pd:
        out['error'] = '项目还没保存过（先用「另存为」给个文件名），没有项目文件夹可收'
        return out
    if project_readonly(proj):
        out['error'] = '这是只读项目，按 §7 不做收拢（它的身份链另行归档）'
        return out
    if not main:
        out['error'] = '项目里还没有视频，没有可收的数据'
        return out
    assets = asset_registry(main, owner, others)
    if not assets:
        out['error'] = '没有找到这个项目的数据（视频不在？指纹算不出来）'
        return out
    shared = set()
    sh_idx = _find_shared_indexes(proj)
    for p in sh_idx:
        shared |= _thumb_index_names(p)
    out['shared_from'] = [_rel_root(p) for p in sh_idx]
    out['shared_n'] = len(shared)
    for e in assets:
        if not isinstance(e, dict):
            continue
        kind = str(e.get('kind') or '')
        name = ASSET_NAMES.get(kind, kind or '数据')
        rel = str(e.get('path') or '')
        src = _abs_asset(e.get('src'))
        if not rel or not src:
            continue
        dst = os.path.join(pd, rel.replace('/', os.sep))
        if kind == 'thumbs':
            out['items'].append(_gather_thumbs(name, rel, os.path.dirname(src), dst, shared))
            continue
        it = {'kind': kind, 'name': name, 'path': rel, 'src': _rel_root(src),
              'bytes': 0, 'files': 0, 'copy_files': 0, 'bytes_copy': 0,
              'stay_files': 0, 'action': 'move', 'msg': '', 'sample': []}
        real = asset_real(src, rel)     # 现在真正会拿来用的那一份（二期规则）
        if os.path.normcase(os.path.abspath(real)) == os.path.normcase(os.path.abspath(dst)):
            # 已经在项目文件夹里。老位置若还剩一份，那是副本（§2 不许留），只提示不删。
            it['action'] = 'already'
            it['msg'] = ('已经在项目文件夹里' if not os.path.exists(src)
                         else '已经在项目文件夹里；老位置还留着一份，自己看着删')
            if os.path.exists(src) and os.path.normcase(os.path.abspath(src)) != \
                    os.path.normcase(os.path.abspath(real)):
                it['stay_files'] = 1
        elif not os.path.exists(real):
            it['action'] = 'missing'
            it['msg'] = '老位置没有这份数据，没什么可搬'
        elif os.path.exists(dst):
            it['action'] = 'conflict'
            it['msg'] = '项目文件夹里已经有同名文件 —— 不覆盖，先自己看是哪份'
        else:
            it['files'] = 1
            try:
                it['bytes'] = int(os.path.getsize(real))
            except OSError:
                pass
            it['msg'] = '搬进项目文件夹'
        out['items'].append(it)
    for it in out['items']:
        out['n_move'] += int(it.get('files') or 0)
        out['n_copy'] += int(it.get('copy_files') or 0)
        out['n_stay'] += int(it.get('stay_files') or 0)
        out['bytes_move'] += int(it.get('bytes') or 0)
        out['bytes_copy'] += int(it.get('bytes_copy') or 0)
        if it.get('action') == 'missing':
            out['missing'] += 1
    out['blocked'] = [x for x in out['items'] if x.get('action') in ('hold', 'conflict')]
    out['ok'] = not out['blocked']
    if out['blocked']:
        out['error'] = '有 %d 项不敢动，见清单' % len(out['blocked'])
    h = hashlib.sha1()
    for it in out['items']:
        h.update(('%s|%s|%s|%d|%d|%d|%d\n' % (
            it.get('kind'), it.get('src'), it.get('path'), int(it.get('files') or 0),
            int(it.get('copy_files') or 0), int(it.get('bytes') or 0),
            int(it.get('bytes_copy') or 0))).encode('utf-8'))
    out['plan_hash'] = h.hexdigest()
    return out


def _move_file(src, dst):
    """搬一个文件：同一个盘是纯改名（不动字节），跨盘才真搬。"""
    d = os.path.dirname(dst)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(src, dst)


def _gather_thumbs_do(sdir, dst, shared):
    """缩略图收拢：共用的复制、其余移动；索引与 meta 跟着搬。

    返回 (搬了几个, 复制了几个, 错误列表) —— 复制的那几张仍留在原目录（别的项目要用）。
    """
    names = _thumb_index_names(os.path.join(sdir, 'index.json'))
    if not os.path.isdir(dst):
        os.makedirs(dst, exist_ok=True)
    n_mv, n_cp, errs = 0, 0, []
    for nm in sorted(names):
        f2 = os.path.join(sdir, nm)
        if not os.path.isfile(f2):
            continue
        keep = os.path.join(dst, nm)
        try:
            if nm in shared:
                if not os.path.exists(keep):
                    shutil.copy2(f2, keep)      # 两个项目共用：原目录留着（§4.3 / §8）
                n_cp += 1
            else:
                _move_file(f2, keep)
                n_mv += 1
        except Exception as e:
            if len(errs) < 5:
                errs.append('%s：%s' % (nm, e))
    for nm in ('index.json', 'meta.json'):
        f2 = os.path.join(sdir, nm)
        if os.path.isfile(f2):
            try:
                _move_file(f2, os.path.join(dst, nm))
                n_mv += 1
            except Exception as e:
                if len(errs) < 5:
                    errs.append('%s：%s' % (nm, e))
    return n_mv, n_cp, errs


def gather_execute(expect='', project=None, main=None, others=(), owner=''):
    """按清单真搬（§7）。expect = 刚才那次的 plan_hash：对不上就一个文件都不动。"""
    plan = gather_plan(project, main, others, owner)
    if not plan.get('ok'):
        return plan
    if expect and expect != plan.get('plan_hash'):
        plan['ok'] = False
        plan['error'] = ('清单和刚才看到的不一样了（文件有增减），什么都没动 —— '
                         '请重新看一遍清单再确认')
        return plan
    if not plan['n_move'] and not plan['n_copy']:
        plan['moved'] = plan['copied'] = 0
        plan['bytes_moved'] = 0
        plan['msg'] = '数据已经都在项目文件夹里了'
        return plan
    pd, proj = plan['project_dir'], ''
    with PROJ_LOCK:
        proj = PROJECT['path']
    # §7「迁移前先把项目文件写进 bak/」；§6.7 只留最近 5 版
    try:
        bd = os.path.join(pd, 'bak')
        os.makedirs(bd, exist_ok=True)
        base = os.path.basename(proj)
        bak = os.path.join(bd, '%s.%s' % (base, time.strftime('%Y%m%d_%H%M%S')))
        shutil.copy2(proj, bak)
        plan['backup'] = _rel_root(bak)
        keep = [f for f in sorted(os.listdir(bd)) if f.startswith(base + '.')]
        for f in keep[:-GATHER_BAK_KEEP]:
            try:
                os.remove(os.path.join(bd, f))
            except OSError:
                pass
    except Exception as e:
        plan['ok'] = False
        plan['error'] = '备份项目文件失败，什么都没搬：%s' % e
        return plan
    shared = set()
    for p in _find_shared_indexes(proj):
        shared |= _thumb_index_names(p)
    moved = copied = b_moved = b_copied = 0
    fails = []
    for it in plan['items']:
        act, kind = it.get('action'), it.get('kind')
        if act not in ('move', 'split'):
            continue
        src = _abs_asset(it.get('src'))
        rel = str(it.get('path') or '')
        dst = os.path.join(pd, rel.replace('/', os.sep))
        if kind == 'thumbs':
            n_mv, n_cp, errs = _gather_thumbs_do(asset_real(src, rel), dst, shared)
            moved += n_mv
            copied += n_cp
            b_moved += int(it.get('bytes') or 0)
            b_copied += int(it.get('bytes_copy') or 0)
            fails.extend(errs)
            continue
        try:
            _move_file(asset_real(src, rel), dst)
            moved += 1
            b_moved += int(it.get('bytes') or 0)
        except Exception as e:
            if len(fails) < 8:
                fails.append('%s：%s' % (it.get('name') or src, e))
    # 搬完立刻按新位置重算并写回项目文件：assets 的 bytes 必须指项目文件夹那份，
    # 否则下次打开会误报「被改过」。然后按新位置重建映射（下一次读取就走项目文件夹）。
    ok, p2, werr = project_write(force=True)
    if ok:
        try:
            proj_map_build(p2, project_read(p2).get('assets'))
        except Exception:
            pass
    plan.update(moved=moved, copied=copied, bytes_moved=b_moved, bytes_copied=b_copied,
                fails=fails, wrote=bool(ok), write_error=werr if not ok else '',
                msg='收拢完成')
    return plan


def project_info():
    with PROJ_LOCK:
        # 空项目（有文件、还没放视频）也算「项目开着」，否则前端会当成没项目、菜单全灰
        info = {'open': bool(PROJECT['main'] or PROJECT['path']), 'name': PROJECT['name'],
                'path': PROJECT['path'], 'main': PROJECT['main'],
                'dirty': bool(PROJECT['dirty']), 'ui': PROJECT['ui'] or {},
                'readonly': bool(PROJECT['readonly'])}
    # 项目文件大小：超过 1 MB 说明有大块数据混进来了（§3）
    try:
        if info['path'] and os.path.isfile(info['path']):
            info['size'] = os.path.getsize(info['path'])
    except OSError:
        pass
    if info.get('size', 0) > PROJECT_MAX_BYTES:
        info['warn'] = ('项目文件已经 %d KB，超过 1 MB —— 说明有大块数据混进项目文件了'
                        % (info['size'] // 1024))
    # 「最近打开」跟着项目信息一起发：前端启动时一次请求就能把文件菜单填满
    info['recent'] = recent_list()
    return info


def project_track_paths():
    """当前项目的全部轨道路径（主视频 + 副轨，§8.4）。"""
    with PROJ_LOCK:
        main = PROJECT['main']
    if not main:
        return []
    try:
        with STATE_LOCK:
            st = get_state(main)
            return [str(t.get('path') or '') for t in normalize_tracks(st, main)
                    if t.get('path')]
    except Exception:
        return [main]


def project_owns(path):
    """这条视频是不是当前项目的任一轨道（§8.4：不再只认主视频）。"""
    if not path:
        return False
    pn = os.path.normcase(os.path.abspath(path))
    for q in project_track_paths():
        if os.path.normcase(os.path.abspath(q)) == pn:
            return True
    return False


def project_snapshot(ui=None):
    """把内存里的状态整理成项目文件的内容。

    main 为空 = 空项目（刚新建、还没放视频）：轨道空、标注空。
    ★ 这里绝不能落到 get_state('') —— key_of('') 会算出当前工作目录，
      凭空写出一个以 cwd 为 key 的状态条目（污染状态文件）。
    """
    with PROJ_LOCK:
        main, name, created = PROJECT['main'], PROJECT['name'], PROJECT['created']
        ppath = PROJECT['path']
        frozen = PROJECT['frozen'] or {}
        if ui is None:
            ui = PROJECT['ui'] or {}
    if main:
        st = get_state(main)
        with STATE_LOCK:
            tracks = [dict(t) for t in normalize_tracks(st, main)]
            annot = {}
            for f in ANNOT_FIELDS:
                v = st.get(f)
                annot[f] = v if v is not None else ([] if f not in ('time', 'viewStart', 'viewSpan',
                                                                   'detectedUntil') else 0)
    else:
        tracks = []
        annot = {f: (0 if f in ('time', 'viewStart', 'viewSpan', 'detectedUntil') else [])
                 for f in ANNOT_FIELDS}
    # 每条视频轨道都记指纹（§3）：路径没变、文件被换过时，唯一能发现的办法。
    # ★ 打开项目时就「对不上」的那条（frozen）保持记录值不重算 —— 否则一保存
    #   就以新文件为准，等于自动覆盖了那条提示（§5 明确禁止）。
    fz_video = frozen.get('video') or {}
    for i, tr in enumerate(tracks):
        if str(i) in fz_video:
            tr['fp'] = str(fz_video[str(i)] or '')
            continue
        f = video_fp(tr.get('path') or '')
        tr['fp'] = f['hash'] if f else ''
    # assets：这个项目用到的数据在哪、是谁的。一期只登记，不搬（§10）
    owner = recent_stem(ppath) or ASSET_OWNER_DEFAULT
    others = [t.get('path') for t in tracks[1:]] if len(tracks) > 1 else ()
    fp_main = None
    if fz_video and str(0) in fz_video and str(fz_video[str(0)] or ''):
        fp_main = {'hash': str(fz_video[str(0)]), 'size': 0}
    assets = asset_registry(main, owner, others, fp_main) if main else []
    # 打开时判「对不上」的数据记录，保存时按原样写回，不拿重算结果盖掉（§5）
    fa = frozen.get('asset') or {}
    if fa:
        idx = {_asset_key(a): a for a in assets}
        for k2, rec in fa.items():
            if not isinstance(rec, dict):
                continue
            cur = idx.get(k2)
            if not cur:
                assets.append(dict(rec))     # 文件都不在了，记录也要留着让人看见
                continue
            for f2 in ('bytes', 'mtime', 'generated', 'thumb_src_bytes', 'thumb_src_mtime',
                       'thumb_src_n_ids', 'thumb_src_n_det'):
                if f2 in rec:
                    cur[f2] = rec[f2]
    return {'format': PROJECT_FMT, 'version': PROJECT_VER, 'timebase': TIMEBASE,
            'name': name or (os.path.splitext(os.path.basename(main))[0] if main else '新项目'),
            'created': created or time.strftime('%Y-%m-%d %H:%M:%S'),
            'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
            'main': main, 'tracks': tracks, 'ui': ui, 'annot': annot,
            # 项目文件夹里各类数据的位置与身份（只记路径与身份，不装数据本身）
            'assets': assets,
            # 人标（身份标注）各变体原样带上：项目文件是唯一真相，见 idlabel_snapshot()
            IDLABEL_KEY: idlabel_snapshot()}


def project_write(path=None, force=False, ui=None):
    """写项目文件；没给 path 就写回原处。返回 (ok, 路径, 错误)。

    force=False 时节流 1 s —— 前端每 3 s 上报一次播放头，每次都落一份
    （241 KB 的状态写成 30 KB 的项目文件，1 s 一次完全不卡）。
    """
    with PROJ_LOCK:
        dest = path or PROJECT['path']
        main = PROJECT['main']
        if dest and not force and time.time() - PROJECT['saved_at'] < 1.0:
            return True, dest, ''
    # 空项目（还没放视频）也有文件：只要 dest 在就能写，别拿 main 挡
    if not dest:
        return False, '', '项目还没有保存过（用「另存为」给个文件名）'
    # ★ 只读项目一个字节都不落盘（§2）：带只读属性的项目文件直接拒写。
    #   前端每 3 秒上报播放头都会走到这儿，所以这里必须是「安静地拒绝」，不能抛异常。
    if project_readonly(dest):
        with PROJ_LOCK:
            PROJECT['readonly'] = True
            PROJECT['dirty'] = False
            PROJECT['saved_at'] = time.time()
        return False, dest, '这是只读项目（文件带只读属性），不改它一个字节（任务书 §2）'
    snap = project_snapshot(ui)
    tmp = dest + '.tmp'
    try:
        d = os.path.dirname(os.path.abspath(dest))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(snap, f, ensure_ascii=False)
        os.replace(tmp, dest)
    except Exception as e:
        return False, dest, '写项目文件失败：%s' % e
    with PROJ_LOCK:
        moved = os.path.normcase(os.path.abspath(dest)) != os.path.normcase(PROJECT['path'] or '')
        PROJECT['path'] = os.path.abspath(dest)
        PROJECT['dirty'] = False
        PROJECT['saved_at'] = time.time()
        PROJECT['readonly'] = False
        if not PROJECT['name']:
            PROJECT['name'] = snap['name']
    # 二期：「另存为」换了项目文件 ⇒ 项目文件夹也跟着换名字，映射必须重建
    if moved:
        proj_map_build(dest, snap.get('assets'))
    # §3：项目文件超过 1 MB 要报警 —— 说明有大块数据混进来了（只在第一次跨过时报一次）
    try:
        sz = os.path.getsize(dest)
    except OSError:
        sz = 0
    if sz > PROJECT_MAX_BYTES:
        k = os.path.normcase(os.path.abspath(dest))
        if k not in _BIG_WARNED:
            _BIG_WARNED.add(k)
            glog('[项目] %s 已经 %d KB，超过 1 MB：有大块数据混进项目文件了' % (dest, sz // 1024))
    # ★ 登记「这个视频归属这个项目文件」：之后哪怕关了项目，在页面上直接打开这个视频，
    #   标注也只写项目文件，不再往 app_state 存副本（数据只有一个主人）
    owner_register(main, dest)
    project_remember()          # 下次启动接着开这个项目（真正的落盘在下一次 save_state）
    recent_push(dest, main)     # 存过一次盘就算「用过的项目」，进文件菜单的最近列表
    return True, os.path.abspath(dest), ''


def project_read(path):
    """读项目文件并做基本校验。返回 dict（原样）。

    `main` 为空是合法的（空项目，还没放视频）；非空但文件不在才算坏。
    """
    with open(path, encoding='utf-8') as f:
        j = json.load(f)
    if not isinstance(j, dict) or j.get('format') != PROJECT_FMT:
        raise ValueError('这不是 TrackNet 项目文件（缺少 format 标记）')
    main = str(j.get('main') or '')
    if main and not os.path.isfile(main):
        raise ValueError('项目里的主视频找不到：%s' % main)
    return j


def project_apply(j, path):
    """把项目内容灌进内存状态（覆盖该主视频当前的状态）。

    老项目（version 1 / 没有 timebase 标记）里的标注是「第一视频本地时间」，
    这里按主轨 offset 一次性升到时间轴时间；升级后立即写回文件（见 api_project_open）。
    """
    # ★ main 为空 = 空项目：一个视频状态都不许碰（abspath('') 会得到 cwd，写坏状态）
    raw_main = str(j.get('main') or '')
    main = os.path.abspath(raw_main) if raw_main else ''
    # 二期：先把「老位置 → 项目文件夹」映射建好，下面的读取（人标补缺 / 轨迹 / 信号）
    # 才会优先用项目文件夹里那份；项目文件夹不存在时表为空，一字不差地退回老位置（§7）。
    proj_map_build(path, j.get('assets'))
    annot = j.get('annot') or {}
    trs = j.get('tracks') or []
    try:
        off = float((trs[0] or {}).get('offset') or 0.0) if trs else 0.0
    except (TypeError, ValueError, AttributeError):
        off = 0.0
    try:
        ver = int(j.get('version') or 1)
    except (TypeError, ValueError):
        ver = 1
    legacy = (ver < PROJECT_VER) or (str(j.get('timebase') or '') != TIMEBASE)
    if main:
        # ★ 打开项目先把内存里这条视频清空，再按项目文件装 —— 项目文件是唯一真相。
        #   原来只覆盖「文件里有的字段」，文件缺某个字段时内存会残留上一个项目的数据
        #   （同一视频被两个项目用时尤其明显）。
        st = state_reset(main)
        with STATE_LOCK:
            for f in ANNOT_FIELDS:
                if f in annot:
                    st[f] = annot[f]
            st['tracks'] = trs
            # 机标「最终回合」是按击球声现算的缓存，换了数据必须让它重算
            st['auto_final'] = []
            st.pop('auto_final_stamp', None)
            if legacy:
                # 老项目：第一视频本地时间 → 时间轴时间
                shift_timeline(st, off)
            st['_timebase'] = TIMEBASE
            st['ui'] = j.get('ui') or {}
            st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        normalize_tracks(st, main)
    # 项目里带了人标、本机却没有这个变体的文件 → 落一份（只补缺，不覆盖）
    wrote = idlabel_restore(j)
    if wrote:
        print('[project] 从项目文件恢复人标：%s' % ', '.join(wrote))
    with PROJ_LOCK:
        PROJECT.update(path=os.path.abspath(path),
                       name=str(j.get('name') or (os.path.basename(main) if main else '新项目')),
                       main=main, ui=j.get('ui') or {},
                       created=str(j.get('created') or ''),
                       dirty=False, saved_at=time.time(),
                       # 只读项目：只读模式，不核对也不提示（§5）
                       readonly=project_readonly(path),
                       # 核对结果由 api_project_open 紧接着填；先清掉上一个项目的
                       frozen=None)
    # ★ 登记「这个视频归属哪个项目文件」：之后哪怕关了项目，这条视频的标注也只在项目文件里，
    #   不往 app_state 存副本（数据只有一个主人）。只读项目也登记 —— 它虽然写不进新标注，
    #   但项目文件里的标注才是唯一真相，不能在 app_state 里再放一份。
    owner_register(main, path)
    project_remember()
    save_state()
    return main


# ---------------- 重启后接上上次的项目 ----------------
# 「哪个项目开着」记进 app_state 的一个特殊键（和 __last__ 一样，不是某个视频的条目）。
# 进程重启时先读它，把项目文件装回来 —— 项目文件是唯一真相，app_state 只是运行时的暂存。
PROJECT_KEY = '__project__'


# ---------------- 文件菜单的「最近打开」 ----------------
# 和 __project__ 一样是 STATE 里的特殊键（不挂在任何视频条目下），随 save_state 落盘。
# 只存绝对路径 + 主视频 + 时间戳；显示名一律从文件名现算，这样「重命名项目」
# 改了文件里的 name 也不会让菜单和标题栏对不上（标题栏也是认文件名）。
RECENT_KEY = '__recent__'
RECENT_MAX = 10


def recent_stem(path):
    """项目文件名 → 显示名：去掉 .tnproj.json / .json（和前端 projTitle 同一规则）。"""
    base = os.path.basename(str(path or ''))
    low = base.lower()
    for suf in (PROJECT_EXT, '.json'):
        if low.endswith(suf):
            base = base[:-len(suf)]
            break
    return base.strip()


def recent_list():
    """最近打开的项目，最新的在前。

    exists=False 表示文件已经不在了（被删 / 移动 / 网络盘没挂）—— 前端标灰，
    点一下会问要不要从历史里删掉。不做静默剔除：盘没挂载时不该丢掉记录。
    """
    with STATE_LOCK:
        raw = STATE.get(RECENT_KEY)
        items = [dict(x) for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
    out = []
    for it in items:
        p = str(it.get('path') or '')
        if not p:
            continue
        it['path'] = p
        it['name'] = recent_stem(p) or str(it.get('name') or '')
        it['exists'] = os.path.isfile(p)
        out.append(it)
    return out[:RECENT_MAX]


def recent_push(path, main=None):
    """把一个项目文件提到「最近打开」最前面（重复的按规范化路径去重）。"""
    if not path:
        return
    p = os.path.abspath(str(path))
    k = os.path.normcase(p)
    with STATE_LOCK:
        raw = STATE.get(RECENT_KEY)
        items = [dict(x) for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
        items = [x for x in items if os.path.normcase(str(x.get('path') or '')) != k]
        items.insert(0, {'path': p, 'main': str(main or ''),
                         'name': recent_stem(p), 'at': time.time()})
        STATE[RECENT_KEY] = items[:RECENT_MAX]


def recent_drop(path):
    if not path:
        return
    k = os.path.normcase(os.path.abspath(str(path)))
    with STATE_LOCK:
        raw = STATE.get(RECENT_KEY)
        if not isinstance(raw, list):
            return
        STATE[RECENT_KEY] = [x for x in raw
                             if os.path.normcase(str(x.get('path') or '')) != k]


def recent_clear():
    with STATE_LOCK:
        STATE.pop(RECENT_KEY, None)


def project_remember():
    with PROJ_LOCK:
        rec = {'path': PROJECT['path'], 'name': PROJECT['name'], 'main': PROJECT['main']}
    with STATE_LOCK:
        # 空项目（有文件、还没放视频）也要记住，否则一重启项目就没了
        if rec['main'] or rec['path']:
            STATE[PROJECT_KEY] = rec
        else:
            STATE.pop(PROJECT_KEY, None)


def project_restore_on_start():
    """进程启动时调用：上次开着项目就接着开；文件没了就安静地当没有项目。"""
    try:
        rec = STATE.get(PROJECT_KEY)
        if not isinstance(rec, dict):
            return
        p = str(rec.get('path') or '')
        if not p or not os.path.isfile(p):
            with STATE_LOCK:
                STATE.pop(PROJECT_KEY, None)
            return
        j = project_read(p)
        project_apply(j, p)
        recent_push(p, PROJECT['main'])   # 自动接上的项目也要在「最近打开」里
        print('已接上上次的项目：%s' % (PROJECT['name'] or p))
    except Exception as e:
        print('上次的项目没接上（%s），按「没有项目」启动' % e)


# ---------------- 多视频并发的按路径状态 ----------------
def play_of(path):
    """这个视频的播放头状态（不存在就建一个）。"""
    k = key_of(path)
    with STATE_LOCK:
        d = PLAY.get(k)
        if d is None:
            d = {'path': os.path.abspath(path), 't': 0.0, 'playing': False, 'at': 0.0}
            PLAY[k] = d
        return d


def play_active(path):
    """最近还在上报「正在播放」才算在播；标签页关掉/切走不会一直触发补扫。"""
    p = play_of(path)
    return bool(p['playing']) and (time.time() - float(p['at'] or 0.0) < PLAY_TIMEOUT)


def sup_of(path):
    k = key_of(path)
    with STATE_LOCK:
        d = SUP.get(k)
        if d is None:
            d = {'manual': False, 'stopped': False}
            SUP[k] = d
        return d


def job_of(path):
    return JOBS.get(key_of(path))


def gen_of(path):
    with STATE_LOCK:
        return int(JOB_GEN.get(key_of(path), 0))


def bump_gen(path):
    k = key_of(path)
    with STATE_LOCK:
        JOB_GEN[k] = int(JOB_GEN.get(k, 0)) + 1
        return JOB_GEN[k]


def active_paths():
    """本服务里被打开过的视频路径（每个路径独立跑缺口调度）。"""
    with STATE_LOCK:
        return [d['path'] for d in PLAY.values()]


def proxy_of(path):
    k = key_of(path)
    with STATE_LOCK:
        d = PROXIES.get(k)
        if d is None:
            d = {'running': False, 'progress': 0.0, 'path': None, 'error': None,
                 'token': None, 'eta': 0, 'started': 0.0, 'dur': 0.0}
            PROXIES[k] = d
        return d


def clip_of(path):
    k = key_of(path)
    with CLIP_LOCK:
        d = CLIPS.get(k)
        if d is None:
            d = {'running': False, 'progress': 0.0, 'path': None, 'error': None,
                 'name': None, 'key': None, 'cached': False}
            CLIPS[k] = d
        return d


def slow_state(out):
    with SLOW_LOCK:
        d = SLOWS.get(out)
        if d is None:
            d = {'running': False, 'error': None, 'started': 0.0}
            SLOWS[out] = d
        return d


# ---------------- 信号轨道缓存 ----------------
# 机标检测时采集的两条原始曲线：击球声强度、画面运动量。
# 检测是在浏览器里增量拿的，刷新一下就没了；这里按视频存一份，
# 刷新页面后还能在时间轴上回看「当时到底听到了什么、看到什么」。
def signal_track_file(path):
    return _locate('signal', path)


def load_signal_track(path):
    if not path:
        return {'hits': [], 'motion': [], 'saved': ''}
    try:
        with open(signal_track_file(path), encoding='utf-8') as f:
            j = json.load(f)
        return {'hits': j.get('hits') or [], 'motion': j.get('motion') or [],
                'saved': j.get('saved', '')}
    except Exception:
        return {'hits': [], 'motion': [], 'saved': ''}


def merge_signal_track(path, hits, motion, ranges, motion_ranges=None):
    """把本次检测采到的信号并进缓存：只替换 ranges 覆盖到的时间段，其余保留。

    ranges        = 声音击球已经分析过的区间（hits 用）
    motion_ranges = 画面运动量已经解码过的区间（motion 用，默认同 ranges）
    两者必须分开：画面比音频快，用画面范围去换 hits 会把「音频还没分析」
    那段的旧击球点清空。
    """
    if not path:
        return
    try:
        old = load_signal_track(path)
        if motion_ranges is None:
            motion_ranges = ranges

        def covered(t, rr):
            return any(a - 0.05 <= t <= b + 0.05 for a, b in rr)

        oh = [h for h in old['hits'] if not covered(h[0], ranges)]
        om = [m for m in old['motion'] if not covered(m[0], motion_ranges)]
        nh = [[round(float(t), 2), round(float(s), 2)] for t, s in (hits or [])]
        nm = [[round(float(t), 2), round(float(v), 4)] for t, v in (motion or [])]
        allh = sorted(oh + nh, key=lambda x: x[0])
        allm = sorted(om + nm, key=lambda x: x[0])
        f = signal_track_file(path)
        if not f:
            return
        os.makedirs(os.path.dirname(f), exist_ok=True)
        data = {'path': os.path.abspath(path),
                'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
                'hits': allh, 'motion': allm}
        tmp = f + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as fh:
            json.dump(data, fh)
        os.replace(tmp, f)
    except Exception:
        pass


# ---------------- 「击球画面」轨道（画面侧指标） ----------------
# 内容：逐帧的「挥拍速度分数」和峰点，前端时间轴画成一条独立轨道。
# 现在由机标扫描（rally_stream 的画面的光流）实时算出并写到这里，
# 也可以仍用 scene_hit.py 离线生成；服务只负责读写文件。
def vhit_file(path):
    return _locate('vhit', path)


# ---------------- 「姿态实验」追踪号 / 轨迹落盘（调试用） ----------------
# 前端 trackRows() 算出的带追踪号结果只活在浏览器内存里，刷新就没了。
# 这里把它原样写到 sig/pose_tracks_<变体>.json，离线排查时读的就是页面真正算出的那一份，
# 不必再用脚本复刻追踪器（复刻一旦和页面不同步，追踪号就对不上）。
def pose_tracks_file(variant, path=None):
    # 只认「字母数字下划线」的名字，其它一律拒绝（不静默改名放行，避免写出莫名其妙的文件）
    v = str(variant or '')
    if not re.fullmatch(r'[A-Za-z0-9_]{1,40}', v):
        return None
    return _locate('pose_tracks', path, variant=v)


# ---------------- 机标菜单「人形检测」（2026-12-10 用户拍板：菜单里单独一个按钮） ----------------
# 一条视频一份，命名跟 signal / vhit / ground 同一套（§4.2）：
#   项目文件夹里 → sig/posescan_v<指纹前 8 位>.json；否则老位置 sig/posescan_<路径哈希 16 位>.json
# 内容与离线实验的 pose_exp_results.json 同形（people[变体] = [[t, [行...]], ...]），
# 页面 ensureVariantTracks 不用改就能吃；追踪仍在页面里算，轨迹照旧写 pose_tracks_<变体>.json。
POSE_JOBS = {}            # key_of(path) -> pose_scan.PoseScanJob
POSE_JOB_LOCK = threading.RLock()


def pose_scan_file(path, create=False):
    """这条视频的人形扫描结果该放哪。create=True 时才建目录（读路径不该有副作用）。"""
    if not path:
        return None
    f = _locate('pose_scan', path)
    if not f:
        return None
    if create:
        try:
            os.makedirs(os.path.dirname(f), exist_ok=True)
        except OSError:
            pass
    return f


def load_pose_scan(path):
    f = pose_scan_file(path)
    if not f or not os.path.isfile(f):
        return None
    try:
        with open(f, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def merge_pose_scan(path, rows, drops, miss, cov, variants, court, fps=30.0):
    """把本次扫到的区间并进缓存：只替换 cov 覆盖到的时间段，其余保留。

    与 merge_signal_track 同一口径：画面扫描是按缺口补的，不能整份覆盖。
    """
    f = pose_scan_file(path, create=True)
    if not f:
        return None
    old = load_pose_scan(path) or {}
    ranges = [(float(a), float(b)) for a, b in (cov or [])]

    def covered(t):
        return any(a - 0.05 <= t <= b + 0.05 for a, b in ranges)

    op = old.get('people') or {}
    od = old.get('dropped') or {}
    out_p, out_d = {}, {}
    for v in (variants or []):
        keep = [r for r in (op.get(v) or []) if not covered(float(r[0]))]
        out_p[v] = sorted(keep + list((rows or {}).get(v) or []),
                          key=lambda r: float(r[0]))
        keepd = [r for r in (od.get(v) or []) if not covered(float(r[0]))]
        out_d[v] = sorted(keepd + list((drops or {}).get(v) or []),
                          key=lambda r: float(r[0]))
    om = [m for m in (old.get('second_miss') or [])
          if not covered(float(m.get('t', -1)))]
    # 覆盖区间取并集再合并相邻段：节流落盘每次都会带来一条「到哪了」的区间，
    # 不合并的话 ranges 会攒出一堆重叠碎片（[[0,0.033],[0,2.967],[0,3.0]]）。
    raw = sorted([(round(float(a), 3), round(float(b), 3))
                  for a, b in list(old.get('ranges') or []) + list(ranges)])
    allr = []
    for a, b in raw:
        if allr and a <= allr[-1][1] + 0.05:
            allr[-1] = (allr[-1][0], max(allr[-1][1], b))
        else:
            allr.append((a, b))
    data = {
        'path': os.path.abspath(path),
        'video': os.path.basename(path),
        'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
        'fps': fps,
        'variants': list(variants or []),
        'court': court,
        'people': out_p,
        'dropped': out_d,
        'second_miss': om + list(miss or []),
        'ranges': [list(r) for r in allr],
    }
    d = os.path.dirname(f)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = f + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(data, fh, ensure_ascii=False, default=float)
    os.replace(tmp, f)
    return f


def _pose_flush(job):
    """pose_scan.PoseScanJob 的落盘回调。"""
    rows, drops, miss, cov = job.snapshot()
    merge_pose_scan(job.path, rows, drops, miss, cov, job.variants, job.court)


def clear_pose_scan(path):
    """删掉这条视频的人形扫描结果（只删这一个文件）。返回删了几个。"""
    f = pose_scan_file(path)
    if f and os.path.isfile(f):
        try:
            os.remove(f)
            return 1
        except OSError:
            return 0
    return 0


_TRACK_IDS_CACHE = {}     # 文件路径 -> (mtime, size, set(号))


def _id_sig(by_id):
    """「号 → 帧集合」的指纹：只看谁在哪几帧，不看文件怎么写。"""
    try:
        txt = '\n'.join('%d:%s' % (int(i), ','.join(str(int(x)) for x in sorted(fs)))
                        for i, fs in sorted((by_id or {}).items()))
    except Exception:
        return ''
    return hashlib.sha1(txt.encode('utf-8')).hexdigest()


def pose_track_ids(variant):
    """当前这一版轨迹里有哪些追踪号；文件不在就返回 None（不拦）。

    缓存按 mtime + 大小失效：人标每改一次都会问一遍，不能每次都解析 10 MB。
    """
    f = pose_tracks_file(variant)
    if not f or not os.path.isfile(f):
        return None
    st = os.stat(f)
    hit = _TRACK_IDS_CACHE.get(f)
    if hit and hit[0] == int(st.st_mtime) and hit[1] == st.st_size:
        return hit[2]
    ids = set()
    try:
        with open(f, encoding='utf-8') as fh:
            tr = json.load(fh)
        for r in (tr.get('rows') or []):
            for d in (r.get('dets') or []):
                try:
                    ids.add(int(d.get('id')))
                except (TypeError, ValueError):
                    pass
    except Exception:
        return None
    _TRACK_IDS_CACHE[f] = (int(st.st_mtime), st.st_size, ids)
    return ids


# ---------------- 身份标注（人工认人） ----------------
# 第三部分「身份识别」的人工真值：哪几段追踪号其实是同一个人。
# 只落在 labels/identity_labels_<变体>.json —— 这是实验标注，不是用户的事件标注，
# 所以**绝不写 app_state / 人标**。
IDLABEL_DIR = os.path.join(ROOT, 'labels')


def identity_labels_file(variant):
    v = str(variant or '')
    if not re.fullmatch(r'[A-Za-z0-9_]{1,40}', v):
        return None
    return _locate('identity_labels', None, variant=v)


# ★ 人标（身份标注 = 哪几段追踪号其实是同一个人）也进项目文件。
# 一个变体只有几 KB（45 个号的 assign + 7 个名字），塞进 annot.idlabel 一点都不占地方。
# 意义：项目文件是唯一真相 —— 换机器、清过 labels/、或另一会话重跑了追踪，
# 都还能从项目里把 04:xx 小时的人工认人结果捞回来。这是第三部分（身份识别）
# 和第二部分（轨迹追踪）调参的唯一真值。
IDLABEL_KEY = 'idlabel'


def idlabel_snapshot():
    """把人标（身份标注）各变体抄一份进项目文件（每个变体几 KB）。

    ★ 2026-12-10 修正（三期搬迁后的真 bug）：以前是扫 IDLABEL_DIR（老位置 `labels/`），
      可搬进项目文件夹 `cache/` 后文件名变成 `identity_labels_<指纹8位>_<变体>.json`，
      老位置又空了 —— 于是 snapshot 一个变体也扫不到，**项目文件的 idlabel 被写成空的**
      （01:45 一次页面刷新触发的自动保存就把它洗掉了）。
      现在先按轨迹变体列表走 identity_labels_file()（二期映射：项目文件夹优先），
      再兜底扫老位置（新变体还没登记进 assets 时）。

    顺带抄上该变体的裁图 meta（377 B）：里面有 src_bytes / src_mtime / src_n_ids，
    即「这份人标对应哪一遍追踪」。人标只有帧号和追踪号，脱离这一版编号就读不懂了
    —— 12-09 就是两版编号混在一起，查了半天。
    """
    out = {'saved': time.strftime('%Y-%m-%d %H:%M:%S'), 'variants': {}, 'meta': {}}
    cand = []                      # [(变体, 真正该读的那份文件)]
    seen = set()
    for v in pose_variants():
        f = identity_labels_file(v)
        if f and os.path.isfile(f):
            cand.append((v, f))
            seen.add(v)
    # 一期止血（§8.5）：不再兜底扫老位置 labels/ —— 那里一旦有别的项目的残留，
    # 就会被当成当前项目的人标抄进项目文件。只认当前项目文件夹里的那一份。
    for v, f in cand:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                j = json.load(fh)
        except (OSError, ValueError):
            continue
        if not (isinstance(j, dict) and isinstance((j.get('data') or {}).get('assign'), dict)):
            continue
        out['variants'][v] = j
        d = _locate('idlabel_thumbs', None, variant=v)
        mf = os.path.join(d, 'meta.json') if d else ''
        try:
            with open(mf, 'r', encoding='utf-8') as fh:
                out['meta'][v] = json.load(fh)
        except (OSError, ValueError):
            pass
    return out


def idlabel_restore(j):
    """项目里带了人标、而本机 labels/ 没有这个变体的文件 → 落一份。

    ★ 只在「本机没有」时写：绝不用旧项目覆盖正在标的那份。
    ★ 2026-12-10 修正：项目文件里 idlabel 一直在**顶层**（见 project_snapshot 的返回），
      这里原来读 `annot.idlabel`，于是「项目里有、本机没有」时永远补不出来。两个都认。
    """
    got = j.get(IDLABEL_KEY) or (j.get('annot') or {}).get(IDLABEL_KEY) or {}
    vs = got.get('variants') if isinstance(got, dict) else None
    if not isinstance(vs, dict):
        return []
    wrote = []
    for v, body in vs.items():
        f = identity_labels_file(v)
        if not f or not isinstance(body, dict):
            continue
        if not isinstance((body.get('data') or {}).get('assign'), dict):
            continue
        if os.path.exists(f):
            continue
        try:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            tmp = '%s.%d.tmp' % (f, os.getpid())
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(body, fh, ensure_ascii=False)
            os.replace(tmp, f)
            wrote.append(v)
        except OSError:
            pass
    return wrote


# ---------------- 「场地活动」轨道（俯视光流） ----------------
# 内容：活动分曲线 + 每帧最多 4 个人（group）的脚位置与位移箭头。
# 由机标扫描（rally_stream 俯视平面的 Farneback）实时算出，服务只负责读写。
def ground_file(path):
    return _locate('ground', path)


# ---------------- 时间轴「频谱图」轨道 ----------------
# 整段音频的频谱图离线生成为 sig/spec_<key>.png（每 20 ms 一列，0–16 kHz），
# 前端按当前视图从这张大图里裁一段画到轨道上。
def spec_png(path):
    return _locate('spec', path, ext='png')


def spec_meta(path):
    return _locate('spec', path, ext='json')


# 频谱的原始列（dB 矩阵）。机标扫描按列实时累积，渲染 PNG 时用它把历史区间
# 并回来 —— 只存 PNG 的话，补扫另一段就会把上一次扫出来的频谱抹掉。
def spec_cols_file(path):
    return _locate('spec', path, ext='npz')


SPEC_ROWS = 80
SPEC_STEP = 0.02
SPEC_FMAX = 16000.0
SPEC_MEM = {}                       # key -> {列号: float32[80] dB}（行 0 = 16 kHz）
SPEC_LOCK = threading.Lock()


def _spec_cols(path):
    k = key_of(path)
    with SPEC_LOCK:
        cols = SPEC_MEM.get(k)
        if cols is not None:
            return cols
        cols = {}
        f = spec_cols_file(path)
        if os.path.isfile(f):
            try:
                with np.load(f) as z:
                    for i, row in zip(z['idx'].tolist(), z['rows']):
                        cols[int(i)] = np.asarray(row, np.float32)
            except Exception:
                cols = {}
        SPEC_MEM[k] = cols
        return cols


def write_live_spec(path, cols, dur=0.0):
    """把扫描新算出的频谱列并进缓存、重绘整张频谱 PNG，返回视频时长（0=没写）。

    cols: {列号: float32[80]}，列号 = round(时间 / 0.02)，第 0 行 = 16 kHz。
    未扫到的列保持纯黑，所以轨道上是「扫到哪显到哪」。
    """
    if not path or not cols:
        return 0.0
    if not dur or dur <= 0:
        try:
            dur = float(probe(path)['duration'] or 0)
        except Exception:
            return 0.0
    if dur <= 0:
        return 0.0
    try:
        import cv2
    except Exception:
        return 0.0
    allc = _spec_cols(path)
    with SPEC_LOCK:
        for i, row in cols.items():
            allc[int(i)] = np.asarray(row, np.float32)
        items = list(allc.items())
    width = max(1, int(round(dur / SPEC_STEP)))
    M = np.full((SPEC_ROWS, width), -110.0, np.float32)
    for i, row in items:
        if 0 <= i < width and len(row) == SPEC_ROWS:
            M[:, i] = row
    mx = float(np.max(M))
    if not np.isfinite(mx):
        return dur
    lo = mx - 70.0                    # 70 dB 动态范围，配色与离线频谱一致
    u = np.clip((M - lo) / 70.0 * 255.0, 0, 255).astype(np.uint8)
    rgb = cv2.applyColorMap(u, cv2.COLORMAP_INFERNO)
    pf = spec_png(path)
    tmp = pf + '.tmp.png'
    try:
        cv2.imwrite(tmp, rgb)
        os.replace(tmp, pf)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        return dur
    # 原始列落盘：换作业 / 重启服务后还能把之前扫过的区间并回来
    try:
        arr_idx = np.fromiter(allc.keys(), np.int32, len(allc)) if allc else np.zeros(0, np.int32)
        arr_rows = (np.stack([allc[int(i)] for i in arr_idx]) if len(arr_idx)
                    else np.zeros((0, SPEC_ROWS), np.float32))
        tmpz = spec_cols_file(path) + '.tmp.npz'
        np.savez(tmpz, idx=arr_idx, rows=arr_rows.astype(np.float32))
        os.replace(tmpz, spec_cols_file(path))
    except Exception:
        pass
    try:
        with open(spec_meta(path), 'w', encoding='utf-8') as f:
            json.dump({'cols': width, 'dur': round(float(dur), 3),
                       'fmax': int(SPEC_FMAX), 'step': SPEC_STEP,
                       'png': os.path.basename(pf)}, f)
    except Exception:
        pass
    return dur


def _vhit_events_from_score(sc):
    """从归一化后的击球画曲线重算「画面峰」（与扫描线程同口径）。

    扫描线程是边解边定峰的，滚动窗口状态一旦丢失（换 pass / 重启 / 补扫），
    就会出现「曲线完整、峰点只剩开头一小段」的落盘。这里用曲线本身确定性地
    重算：阈值 = max(0.05, 最近 120 s 的 p90)，峰间最小 0.45 s。
    """
    n = len(sc)
    if n < 20:
        return [[round(float(sc[i][0]), 2), round(float(sc[i][1]), 3)]
                for i in range(n)]
    T = np.array([p[0] for p in sc], float)
    S = np.array([p[1] for p in sc], float)
    ev, pk = [], None
    thr = 0.05
    for i in range(n):
        if i % 10 == 0:
            j0 = np.searchsorted(T, T[i] - 120.0)
            w = S[j0:i + 1]
            if len(w) >= 20:
                thr = max(0.05, float(np.percentile(w, 90)))
        t, v = float(T[i]), float(S[i])
        if v >= thr:
            if pk is None:
                pk = [t, v]
            elif t - pk[0] < 0.45:
                if v > pk[1]:
                    pk = [t, v]
            else:
                ev.append([round(pk[0], 2), round(pk[1], 3)])
                pk = [t, v]
        elif pk is not None and t - pk[0] >= 0.45:
            ev.append([round(pk[0], 2), round(pk[1], 3)])
            pk = None
    if pk is not None:
        ev.append([round(pk[0], 2), round(pk[1], 3)])
    return ev


def merge_vhit_track(path, score, events, ranges):
    """把扫描实时算出的击球画并入 sig/vhit_<key>.json（扫过的区间覆盖旧值）。

    score: [(t, 0~1)]，events: [(t, 分数)]，ranges: 这次扫过的区间。
    没扫到的区间保留上一次的结果，避免补扫一段就把别的段抹掉。
    """
    if not path:
        return
    try:
        old = load_vhit(path)
    except Exception:
        old = {}
    rs = [(float(a), float(b)) for a, b in (ranges or [])]

    def covered(t):
        return any(a - 1e-6 <= t <= b + 1e-6 for a, b in rs)

    sc = [p for p in (old.get('score') or [])
          if len(p) >= 2 and not covered(float(p[0]))]
    ev = [e for e in (old.get('events') or [])
          if len(e) >= 2 and not covered(float(e[0]))]
    sc = sorted(sc + [[round(float(t), 3), round(float(v), 3)] for t, v in score],
                key=lambda x: float(x[0]))
    # 峰点不再依赖实时状态：只要曲线在，就按同一口径全量重算
    ev = _vhit_events_from_score(sc)
    j = {'schema': 1, 'path': os.path.abspath(path), 'fps': 10.0,
         't0': sc[0][0] if sc else 0.0, 't1': sc[-1][0] if sc else 0.0,
         'score': sc, 'events': ev,
         'stats': {'n_events': len(ev), 'frames': len(sc), 'live': True},
         'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
    try:
        tgt = vhit_file(path)
        if not tgt:
            return
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        tmp = tgt + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(j, f, ensure_ascii=False)
        os.replace(tmp, tgt)
    except Exception:
        pass


def load_vhit(path):
    if not path:
        return {'score': [], 'events': [], 'saved': '', 'stats': {}}
    try:
        with open(vhit_file(path), encoding='utf-8') as f:
            j = json.load(f)
        if int(j.get('schema') or 0) != 1:
            return {'score': [], 'events': [], 'saved': '', 'stats': {}}
        return {'score': j.get('score') or [], 'events': j.get('events') or [],
                'saved': j.get('saved', ''), 'stats': j.get('stats') or {},
                't0': j.get('t0'), 't1': j.get('t1')}
    except Exception:
        return {'score': [], 'events': [], 'saved': '', 'stats': {}}


def merge_ground_track(path, score, groups, sdiff, ranges):
    """把扫描实时算出的「地面活动」并入 sig/ground_<key>.json。

    score: [(t, 0~1)] 位移算法总分；
    groups: [(t, [[x0, y0, x1, y1, cx, cy, dx, dy, 分, 面积], ...])]；
    sdiff: [(t, 0~1)] 俯视灰度差分（帧差算法 / 发球检测用）；
    ranges 是这次扫过的区间，区间外旧数据保留。
    """
    if not path:
        return
    try:
        old = load_ground(path)
    except Exception:
        old = {}
    rs = [(float(a), float(b)) for a, b in (ranges or [])]

    def covered(t):
        return any(a - 1e-6 <= t <= b + 1e-6 for a, b in rs)

    def rg(g):
        out = []
        for item in (g or []):
            if item and isinstance(item[0], list):
                # item 是一个 group：[轮廓, cx, cy, dx, dy, 分, 面积]
                contour = [[int(x), int(y)] for x, y in item[0]]
                out.append([contour] + [round(float(v), 3) for v in item[1:]])
            else:
                out.append([round(float(v), 3) for v in item])
        return out

    # 这一遍完全没算出位移/帧差（通常是扫描时还没有球场标定，_gH 为 None），
    # 说明算法根本没跑，而不是「跑出来是空的」。此时保留区间内的旧数据，
    # 否则一次没标定好的扫描会把之前算好的轨道清空。
    no_ground = not groups and not sdiff
    sc = [p for p in (old.get('score') or [])
          if len(p) >= 2 and not covered(float(p[0]))]
    if no_ground:
        gp = list(old.get('groups') or [])
        sg = list(old.get('sdiff') or [])
    else:
        gp = [g for g in (old.get('groups') or [])
              if len(g) >= 2 and not covered(float(g[0]))]
        sg = [p for p in (old.get('sdiff') or [])
              if len(p) >= 2 and not covered(float(p[0]))]
    sc = sorted(sc + [[round(float(t), 3), round(float(v), 4)] for t, v in score],
                key=lambda x: float(x[0]))
    gp = sorted(gp + [[round(float(t), 3), rg(g)] for t, g in groups],
                key=lambda x: float(x[0]))
    sg = sorted(sg + [[round(float(t), 3), round(float(v), 4)] for t, v in sdiff],
                key=lambda x: float(x[0]))
    j = {'schema': 1, 'path': os.path.abspath(path), 'fps': 10.0,
         't0': sc[0][0] if sc else 0.0, 't1': sc[-1][0] if sc else 0.0,
         'score': sc, 'groups': gp, 'sdiff': sg,
         'stats': {'frames': len(sc), 'group_frames': len(gp), 'live': True},
         'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
    try:
        tgt = ground_file(path)
        if not tgt:
            return
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        tmp = tgt + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(j, f, ensure_ascii=False)
        os.replace(tmp, tgt)
    except Exception:
        pass


def load_ground(path):
    if not path:
        return {'score': [], 'groups': [], 'sdiff': [],
                'saved': '', 'stats': {}}
    try:
        with open(ground_file(path), encoding='utf-8') as f:
            j = json.load(f)
        if int(j.get('schema') or 0) != 1:
            return {'score': [], 'groups': [], 'sdiff': [],
                    'saved': '', 'stats': {}}
        return {'score': j.get('score') or [], 'groups': j.get('groups') or [],
                'sdiff': j.get('sdiff') or [],
                'saved': j.get('saved', ''), 'stats': j.get('stats') or {},
                't0': j.get('t0'), 't1': j.get('t1')}
    except Exception:
        return {'score': [], 'groups': [], 'sdiff': [],
                'saved': '', 'stats': {}}


# ---------------- 0.25× 保音高慢放音频 ----------------
# 浏览器在 0.25× 用自带时间伸缩会吞样本（断续），关掉又降调。
# 用 ffmpeg rubberband 生成一份「慢放但音高不变」的音频，前端静音视频、
# 用 <audio> 按位置同步播放；生成放在后台线程，不阻塞当前播放。
# 前端下拉框可切换 rubberband 的音色参数，用于 A/B 试听。
SLOW_VARIANTS = {
    'crisp':  '',                                     # 默认：瞬态最清晰
    'mixed':  ':transients=mixed',                    # 瞬态/平稳折中
    'smooth': ':transients=smooth:smoothing=on',      # 更平滑、瑕疵更少
    'long':   ':window=long',                         # 频率分辨率更高
}


def slow_variant_key(variant):
    v = (variant or 'crisp').strip().lower()
    return v if v in SLOW_VARIANTS else 'crisp'


def slow_audio_file(path, rate=0.25, variant='crisp'):
    v = slow_variant_key(variant)
    return _locate('slow', path, name='%s_rb_%s.m4a' % (
        str(rate).replace('.', '_'), v))


def slow_audio_ready(path, rate=0.25, variant='crisp'):
    return bool(path) and os.path.isfile(slow_audio_file(path, rate, variant))


def start_slow_audio(path, rate=0.25, variant='crisp'):
    """后台生成慢放保音高音频；已存在或同一份正在生成则直接返回。"""
    v = slow_variant_key(variant)
    if not path or slow_audio_ready(path, rate, v):
        return
    out = slow_audio_file(path, rate, v)
    if not out:
        return
    st = slow_state(out)
    with SLOW_LOCK:
        if st['running']:
            return
        st.update(running=True, error=None, started=time.time())

    def work():
        tmp = out + '.part.m4a'
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            # rubberband 的保音高时间伸缩质量明显好于 atempo（尤其 4× 慢放）
            filt = 'rubberband=tempo=%g%s' % (float(rate), SLOW_VARIANTS[v])
            cmd = [FFMPEG, '-y', '-v', 'error', '-i', path, '-vn',
                   '-filter:a', filt,
                   '-c:a', 'aac', '-b:a', '160k',
                   '-movflags', '+faststart', tmp]
            p = subprocess.run(cmd, capture_output=True)
            if p.returncode == 0 and os.path.isfile(tmp):
                os.replace(tmp, out)
            else:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                with SLOW_LOCK:
                    st['error'] = ((p.stderr or b'').decode('utf-8', 'ignore')[:300]
                                   or 'ffmpeg 失败')
        except Exception as e:
            with SLOW_LOCK:
                st['error'] = str(e)
        finally:
            with SLOW_LOCK:
                st['running'] = False

    threading.Thread(target=work, daemon=True).start()


def clear_cache_file(f):
    """把缓存文件挪成 .bak-<时间戳>（不真删，可恢复），返回备份路径。

    「机标」的清除要连「机标击球（画面）」一起清，但那份缓存是 scene_hit.py
    离线分析出来的，重算要几分钟 —— 挪走比删掉安全，万一还要用再挪回来。
    """
    if not f or not os.path.isfile(f):
        return ''
    stamp = time.strftime('%Y%m%d-%H%M%S')
    bak = '%s.bak-%s' % (f, stamp)
    i = 1
    while os.path.exists(bak):
        bak = '%s.bak-%s-%d' % (f, stamp, i)
        i += 1
    try:
        os.replace(f, bak)
        return bak
    except Exception:
        return ''


def blank_state(path):
    return dict(path=path, time=0.0, viewStart=0.0, viewSpan=0.0,
                manual=[], auto=[], auto_final=[], detectedUntil=0.0, hits=[], neg_hits=[], auto_hits=[],
                landings=[], hits_audible=[], man_events=[], coverage=[], auto_lands=[],
                shoe_cont=[], shoe_burst=[], footstep=[],
                auto_shoe_cont=[], auto_shoe_burst=[], auto_footstep=[],
                vhit_manual=[],
                coverage_motion=[], coverage_seg=[], updated='')


def state_reset(path):
    """把内存里这条视频的状态恢复成空白壳（标注 / 播放头 / 场地全清）。

    ★ 2026-12-10 用户口径：新建项目就是空白项目 —— 不许把别处的标注「继承」进来。
      想让新项目接着原来的标注干活，请打开原来那个项目（`project_apply` 会从它的
      项目文件装回来）。
    ★ 调用前必须确保旧项目已经落盘（`api_project_new` / `api_project_addvideo` 都在
      `project_write(旧项目)` 之后才走到这里），否则旧项目没存的改动会跟着内存一起没。
    """
    k = key_of(path)
    with STATE_LOCK:
        STATE[k] = blank_state(os.path.abspath(path))
        st = STATE[k]
    return st


def get_state(path):
    k = key_of(path)
    with STATE_LOCK:
        if k not in STATE:
            STATE[k] = blank_state(os.path.abspath(path))
        st = STATE[k]
        # 兼容旧的状态文件（没有 hits / neg_hits / auto_hits / landings 字段）
        for f, d in (('manual', []), ('auto', []), ('hits', []), ('neg_hits', []), ('auto_hits', []),
                     ('landings', []), ('hits_audible', []), ('man_events', []),
                     ('coverage', []), ('auto_lands', []),
                     ('shoe_cont', []), ('shoe_burst', []), ('footstep', []),
                     ('auto_shoe_cont', []), ('auto_shoe_burst', []), ('auto_footstep', []),
                     ('vhit_manual', []),
                     ('coverage_motion', []), ('coverage_seg', []),
                     ('time', 0.0), ('viewStart', 0.0), ('viewSpan', 0.0),
                     ('detectedUntil', 0.0), ('updated', '')):
            if f not in st:
                st[f] = d
        # 旧状态只有一本 coverage —— 迁移时把它同时当成画面和回合的账本，
        # 宁可多认一点，也不要让界面显示「什么都没扫过」。
        if not st['coverage_motion'] and st['coverage']:
            st['coverage_motion'] = [list(x) for x in st['coverage']]
        if not st['coverage_seg'] and st['coverage']:
            st['coverage_seg'] = [list(x) for x in st['coverage']]
        # 老状态里的标注是第一视频本地时间 → 升到时间轴时间（幂等）
        ensure_timebase(st)
        return st


def ground_sig(path):
    """ground 文件的轻量签名（修改时间 + 大小），用于判断地面数据是否变化。

    不能为了判断缓存是否有效去解析 28 MB 的 ground JSON：/api/state 每 3 秒
    被前端轮询一次，解析一次约 0.7 s，且解析期间持有 GIL，会把 /video 的
    流式发送线程卡住 1 s 以上，播放表现为周期性一顿一顿。
    """
    try:
        s = os.stat(ground_file(path))
        return (s.st_mtime_ns, s.st_size)
    except Exception:
        return None


def auto_final_stamp(path, hits, sig=None):
    """机标最终回合的缓存戳：计划版本 + 击球数 + ground 文件签名。

    rally_stream 发布和 ensure_auto_final 兜底都用这一个函数生成，格式保持一致，
    否则两边互相认不出对方的缓存，又会退回每次请求解析 28 MB JSON。
    sig 传「读取 ground 之前」取的签名，避免戳指向比数据更新的文件。
    """
    import rally_plan
    return (rally_plan.PLAN_VERSION, len(hits), ground_sig(path) if sig is None else sig)


def ensure_auto_final(st, path):
    """按「击球声链 + 发球画 + 死球画」重算最终机标回合（后端统一负责）。

    rally_stream 每次发布时也会算；这里兜底老状态：数据没变就复用缓存，
    变了才重算（整片约 0.1 s，只会在状态/地面数据更新后发生）。
    缓存戳用 ground 文件的签名而不是解析后的内容 —— 避免每次请求都解析
    28 MB JSON（见 ground_sig）。
    """
    try:
        with STATE_LOCK:
            hits = list(st.get('auto_hits') or [])
        sig = ground_sig(path)
        stamp = auto_final_stamp(path, hits, sig)
        with STATE_LOCK:
            if st.get('auto_final_stamp') == stamp:
                return st.get('auto_final') or []
        import rally_plan
        sdiff = (load_ground(path).get('sdiff') or [])
        # 击球声是时间轴时间，ground 的 sdiff 是视频本地时间：先换回本地再算
        off = tl_off(path)
        hits_local = []
        for h in hits:
            try:
                hits_local.append([float(h[0]) - off, float(h[1])])
            except (TypeError, ValueError, IndexError):
                continue
        final = rally_plan.build(hits_local, sdiff)
        for g in final:                     # 结果再升回时间轴
            if isinstance(g, dict):
                for f in ('start', 'end'):
                    if f in g:
                        try:
                            g[f] = round(float(g[f]) + off, 3)
                        except (TypeError, ValueError):
                            pass
        with STATE_LOCK:
            st['auto_final'] = final
            st['auto_final_stamp'] = stamp
        return final
    except Exception:
        with STATE_LOCK:
            return st.get('auto_final') or []


# 击球播种已停用（任务书 §9.3 第 9 条）：sig/manual.csv 与 segments.json 已移进
# annot 项目的实验区，打开项目不再拿它们预置人标 —— 项目文件才是唯一真相。


def hevc_codec_str(vcodec, profile, level, tag):
    """给浏览器 canPlayType 用的 codec 串。

    HEVC 必须带 profile/level 才准：光写 "hvc1" 浏览器一律回空字符串
    （会误判成「放不了」）。profile_idc：Main=1、Main10=2；
    compat 位 Main 是 0x06；level 直接用 ffprobe 的 level_idc（4.1 → 123）。
    """
    if str(vcodec or '').lower() != 'hevc':
        return ''
    prof = {'Main': 1, 'Main 10': 2, 'Main Still Picture': 3}.get(profile or 'Main', 1)
    compat = 6 if prof == 1 else 0
    try:
        lv = int(level or 93)
    except Exception:
        lv = 93
    return '%s.%d.%d.L%d.B0' % (tag or 'hvc1', prof, compat, lv)


def probe(path):
    r = subprocess.run([FFPROBE, '-v', 'error', '-show_entries',
                        'format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate,profile,level,codec_tag_string'
                        ':stream_side_data=rotation:stream_tags=rotate',
                        '-of', 'json', path], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.strip()[:300])
    j = json.loads(r.stdout or '{}')
    dur = float(j.get('format', {}).get('duration') or 0)
    v = next((s for s in j.get('streams', []) if s.get('codec_type') == 'video'), {})
    a = next((s for s in j.get('streams', []) if s.get('codec_type') == 'audio'), None)
    fps = 0.0
    try:
        num, den = (v.get('avg_frame_rate') or '0/0').split('/')
        if float(den):
            fps = round(float(num) / float(den), 3)
    except Exception:
        pass
    vcodec = v.get('codec_name', '')
    # 手机竖拍是「1920×1080 编码 + rotation=-90」：播放器显示的是转正后的 1080×1920。
    # 这里把宽高按旋转换过来，否则前端按 16:9 排版，画面会被放进一个过宽的格子里、
    # 两侧留黑，放大镜的坐标映射也会整体错位（2026-12-08 用户报的两个 bug）。
    w, h = v.get('width', 0), v.get('height', 0)
    rot = 0
    try:
        for sd in (v.get('side_data_list') or []):
            if 'rotation' in sd:
                rot = int(round(float(sd['rotation'])))
                break
        if not rot:
            rot = int(float((v.get('tags') or {}).get('rotate') or 0))
    except (TypeError, ValueError):
        rot = 0
    if abs(rot) % 180 == 90:
        w, h = h, w
    return dict(duration=round(dur, 3), vcodec=vcodec,
                width=w, height=h, fps=fps, rotation=rot,
                has_audio=a is not None, acodec=(a or {}).get('codec_name', ''),
                profile=v.get('profile', ''), level=v.get('level', 0),
                tag=v.get('codec_tag_string', ''),
                codec_str=hevc_codec_str(vcodec, v.get('profile', ''),
                                          v.get('level', 0), v.get('codec_tag_string', '')))


def playable(info):
    vok = info['vcodec'] in ('h264', 'vp8', 'vp9', 'av1')
    aok = (not info['has_audio']) or info['acodec'] in ('aac', 'mp3', 'opus', 'vorbis', 'flac')
    return bool(vok and aok)


def token_for(path):
    t = hashlib.sha1(key_of(path).encode()).hexdigest()[:12]
    TOKENS[t] = path
    return t


# ---------------- 流式检测 ----------------
# 以脚本方式启动时本模块名为 __main__，让 rally_stream 里的
# `import app_server` 复用同一个模块，避免出现两份独立 STATE。
sys.modules.setdefault('app_server', sys.modules[__name__])
from rally_stream import DetectJob


# ---------------- 缺口调度 ----------------
def cur_duration(path):
    """视频时长（ffprobe 结果按视频缓存起来，别每次调度都跑一遍）。"""
    k = key_of(path)
    with STATE_LOCK:
        if _DUR.get(k, 0) > 0:
            return _DUR[k]
    try:
        d = float(probe(path)['duration'])
    except Exception:
        d = 0.0
    with STATE_LOCK:
        _DUR[k] = d
    return d


def gap_info(path=None):
    """指定视频的缺口情况：还剩哪些缺口没机标数据、覆盖率多少。

    用的是「有效覆盖」= 账本 + 正在扫的那部分，所以显示出来的缺口
    不会把当前正在扫的一段算成缺口。
    """
    path = path or CURRENT.get('path')
    if not path:
        return dict(gaps=[], covered=0.0, duration=0.0)
    dur = cur_duration(path)
    st = get_state(path)
    cov = effective_coverage(st, job_of(path))
    gs = gapfill.gaps(cov, dur)
    return dict(gaps=[[round(a, 2), round(b, 2)] for a, b in gs],
                covered=round(gapfill.covered_ratio(cov, dur), 4),
                duration=round(dur, 2))


def kill_job(job, wait=True):
    """停掉一个检测作业并等它收尾写回（最多 10 秒）。

    retargeting 置位期间对外仍报 running，前端不会误判「检测结束」而停掉轮询。
    返回 True = 确实退出了；False = 还没退出（此时不能再起新作业，
    否则两个作业会同时往状态里写，把结果搅乱）。
    """
    if not job:
        return True
    job.retargeting = True
    job.kill()
    if not wait:
        return False
    for _ in range(200):
        if job._finished:
            return True
        time.sleep(0.05)
    return bool(getattr(job, '_finished', False))


def start_gap_job(path, dur, target, playhead, foreground=False):
    """按缺口起一个机标作业：从播放头那一侧开始扫这个缺口。

    扫描段按 gapfill.split_for_playhead 切分（先扫播放头右边，再回头扫左边），
    所以「刚打开视频就播放」时结果还是从播放头右边开始出。

    foreground=False（默认）= 后台补扫，**绝对不能动用户的播放画面**。
    """
    segs = gapfill.split_for_playhead(target, playhead, GAP_MARGIN, dur)
    if not segs:
        return None
    job = DetectJob(path, segs[0][0], segs[-1][1], segments=segs, duration=dur)
    job.foreground = bool(foreground)
    JOBS[key_of(path)] = job
    bump_gen(path)
    job.start()
    return job


def job_pending(job):
    """作业还没扫到的区间：当前 pass 的剩余部分 + 后面所有 pass。"""
    out = []
    passes = list(getattr(job, 'passes', []) or [])
    vi = int(getattr(job, 'vpass', 0) or 0)
    for i in range(max(0, vi), len(passes)):
        a, b = passes[i]
        if i == vi:
            # 当前这一遍还没扫的部分是 [扫描位置, 这一遍的末尾]
            vt = float(getattr(job, 'video_t', a) or a)
            if vt > a + 0.05:
                a = vt
        if b - a > 0.05:
            out.append((a, b))
    return out


def job_covered(job):
    """作业**声音击球**已经分析过的区间（跑完的遍 + 当前遍音频到哪）。

    覆盖账本每 ~0.9s 才落一次账，光看账本会把「刚扫过、还没落账」的那一段
    误当成缺口 —— 调度器会以为那儿还缺数据，于是把正在扫的作业又换掉，
    变成「起了就杀、杀了又起」的死循环。所以判断缺口时要把在扫的部分算进去。
    这里只算音频（画面会比它快很多，用画面会谎报）。
    """
    out = list(getattr(job, 'cov_hits', []) or [])
    ps = float(getattr(job, 'pass_start', 0) or 0)
    pe = float(getattr(job, 'pass_end', 0) or 0)
    try:
        pos = float(job._audio_pos())
    except Exception:
        pos = float(getattr(job, 'video_t', ps) or ps)
    if pos > ps + 0.05:
        out.append((ps, min(pe, pos)))
    return out


def effective_coverage(st, job=None):
    """账本 + 正在扫的部分 = 真正「已经有机标数据」的范围。

    返回的是**视频本地时间**（机标作业 / 缺口调度都按本地时间跑）；
    state 里的账本是时间轴时间，这里先减掉主轨 offset。
    """
    off = 0.0
    trs = st.get('tracks') or []
    if trs:
        try:
            off = float(trs[0].get('offset') or 0.0)
        except (TypeError, ValueError, AttributeError):
            off = 0.0
    cov = []
    for r in (st.get('coverage') or []):
        try:
            cov.append([float(r[0]) - off, float(r[1]) - off])
        except (TypeError, ValueError, IndexError):
            continue
    if job is not None and not getattr(job, '_finished', True):
        cov = cov + job_covered(job)
    return gapfill.merge(cov)


def need_switch(job, win_hole):
    """观察窗里缺的那一块，现在要不要打断当前作业去补它？

    唯一「不用打断」的情况：那块缺口就在**扫描位置的前沿**
    （作业本来就快扫到了）—— 打断只会白白重启一遍 ffmpeg，前功尽弃。

    其余一律打断：
    - 缺口在扫描位置**前面很远**（用户跳到了扫描进度的前头）→ 立刻切过去，
      否则用户要等很久才看到自己那段有机标数据；
    - 缺口在扫描位置**后面**（作业已经扫过去了那儿还是空的）→ 立刻切过去补。

    ★ 这里只看「观察窗」，**不再**在观察窗已满足时改去补「整片最早的缺口」。
      旧实现两个目标互相打架：窗口缺数据 → 切到窗口的缺口 → 窗口补上了 →
      又切回整片最早的缺口 → 窗口又缺了 → 再切回去……
      实测 3 小时长片上 1 分钟内换了 119 次作业，黄色扫描线在「播放头」
      和「整片开头」之间来回跳。
    """
    if not win_hole:
        return False
    if getattr(job, 'foreground', False):
        # 用户手动点的「机标」：让它按自己的目标顺序扫完，别被播放头带着反复重启。
        # 现在人形检测每帧都跑，扫描速度低于 1 倍播放；再跟着播放头切作业会一直原地打转。
        return False
    vt = float(getattr(job, 'video_t', 0) or 0)
    a, b = win_hole
    if a - vt <= GAP_SLACK and b > vt:
        return False        # 缺口就在扫描前沿，马上就扫到，别打断
    return True


def supervise_once(path):
    """缺口调度的一拍（针对一个视频）：盯住播放头后面 0~30s，按需起作业 / 换作业。

    每个打开过的视频各跑一份调度；目标只有**一个**来源 —— 缺口列表。
    观察窗只负责给缺口排优先级，不能变成第二个独立目标（那就会乒乓，见 need_switch 的说明）。
    """
    if not path:
        return
    sup = sup_of(path)
    if sup.get('stopped'):
        return          # 用户终止过了：别再自己起作业
    if time.time() - _LAST_USER_ACTION.get(key_of(path), 0.0) < USER_ACTION_GRACE:
        return          # 用户刚点过「机标」：让用户那一手先落地，监督线程别插队
    dur = cur_duration(path)
    if dur <= 1.0:
        return
    st = get_state(path)
    job = job_of(path)
    playing = play_active(path)
    p = float(play_of(path).get('t') or 0.0)
    # 真正「已经有机标数据」的范围 = 账本 + 正在扫的那部分
    eff = effective_coverage(st, job)
    gs = gapfill.gaps(eff, dur)
    # 观察窗（播放头后面 0~30s）里缺的那一块，落在哪个缺口上
    win_gap = None
    win_hole = None
    if playing and gs:
        w0 = max(0.0, min(p, max(0.0, dur - 0.5)))
        w1 = min(dur, p + GAP_WINDOW)
        for g in gs:
            h = gapfill.window_hole(g, w0, w1)
            if h:
                win_gap, win_hole = g, h
                break

    if job and not job._finished:
        # 有作业在跑：只有当它不会去补观察窗里缺的那块时才打断它。
        # 窗口一旦被补上就让它把当前缺口扫完，绝不回头抢别的缺口。
        sw = need_switch(job, win_hole) if win_gap else False
        glog('tick %s p=%.1f win_gap=%s hole=%s job[%s..%s] vt=%s -> %s'
             % (os.path.basename(path), p, win_gap, win_hole,
                getattr(job, 'pass_start', None), getattr(job, 'pass_end', None),
                getattr(job, 'video_t', None), 'SWITCH' if sw else 'keep'))
        if win_gap and sw:
            paused = bool(getattr(job, 'pause', False))
            fg = bool(getattr(job, 'foreground', False))
            if not kill_job(job):
                return              # 旧作业还没退出，别起第二个
            # 换作业时保留「前台/后台」属性：用户主动点的机标即使被缺口调度
            # 切了段，也还是前台模式（画面跟着走）；后台补扫则一直是后台。
            new = start_gap_job(path, dur, win_gap, p, foreground=fg)
            if new is not None:
                new.pause = paused
        return

    # 没有作业在跑：挑下一个缺口开扫
    if not gs:
        sup['manual'] = False        # 整片补齐了，手动模式也结束
        return
    paused = bool(getattr(job, 'pause', False)) if job else False
    if paused:
        return                      # 用户暂停了，别再起新作业
    if not playing and not sup.get('manual'):
        return
    target = win_gap or gapfill.order_gaps(gs, p)[0]
    new = start_gap_job(path, dur, target, p)
    if new is not None:
        new.pause = paused


def supervisor_loop():
    while True:
        try:
            SUP_WAKE.wait(timeout=0.5)
        except Exception:
            pass
        SUP_WAKE.clear()
        # 每个打开过的视频各调度一拍：两个标签页可以各扫各的。
        for path in active_paths():
            try:
                supervise_once(path)
            except Exception:
                pass



# ---------------- 代理转码 ----------------
def _proxy_ok(out, src_dur=0.0):
    """缓存里的副本是不是能用的成品。

    上一次转码如果被中断（关窗口、断网、磁盘满），cache 里会留下半截 mp4。
    浏览器拿到半截文件可能报「时长只有 2 分钟」这种莫名其妙的情况，
    甚至根本解不出元数据、点进度条也没反应 —— 所以复用之前先验一遍。
    """
    try:
        r = subprocess.run([FFPROBE, '-v', 'error', '-show_entries',
                            'format=duration', '-of', 'json', out],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            return False
        d = float(json.loads(r.stdout or '{}').get('format', {}).get('duration') or 0)
    except Exception:
        return False
    if d <= 0:
        return False
    if src_dur and d < src_dur * 0.9:      # 明显比原片短 → 是半截文件
        return False
    return True


def build_proxy(path):
    out = _locate('proxy', path)
    px = proxy_of(path)
    if not out:
        px.update(running=False, progress=0.0, path=None,
                  error='还没有打开项目：代理视频只能生成在项目文件夹里', token=None,
                  eta=0, started=time.time(), dur=0.0)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + '.part'                   # 转码先写 .part，成功后再改名
    px.update(running=True, progress=0.0, path=None, error=None, token=None,
              eta=0, started=time.time(), dur=0.0)
    try:
        src_dur = float(probe(path)['duration'] or 0)
    except Exception:
        src_dur = 0.0
    px['dur'] = src_dur
    # 已经有成品：验一遍，坏的就删掉重转
    if os.path.exists(out) and os.path.getsize(out) > 1024 * 1024:
        if _proxy_ok(out, src_dur):
            px.update(running=False, progress=1.0, path=out, token=token_for(out))
            return
        try:
            os.remove(out)
        except OSError:
            pass

    def on_progress(line):
        """-progress 的 out_time_ms 其实是微秒；顺便算个预计剩余时间。"""
        if not line.startswith('out_time_ms='):
            return
        try:
            pos = int(line.split('=')[1]) / 1e6
        except Exception:
            return
        px['progress'] = min(0.99, pos / (src_dur or 1.0))
        if pos > 3:
            el = time.time() - (px['started'] or time.time())
            px['eta'] = int((src_dur - pos) / pos * el)

    def work():
        try:
            dur = src_dur or 1.0
            base = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-i', path,
                    '-vf', 'scale=-2:720', '-c:a', 'aac', '-b:a', '128k',
                    '-movflags', '+faststart', '-progress', 'pipe:1', tmp]
            cmd = base[:6] + ['-c:v', 'h264_qsv', '-global_quality', '24'] + base[6:]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, bufsize=1)
            for line in p.stdout:
                on_progress(line)
            p.wait()
            if p.returncode != 0:
                cmd = base[:6] + ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24'] + base[6:]
                p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     text=True, bufsize=1)
                for line in p.stdout:
                    on_progress(line)
                p.wait()
            if p.returncode == 0 and os.path.exists(tmp):
                os.replace(tmp, out)        # 完整转完才算成品
                px.update(running=False, progress=1.0, path=out, token=token_for(out),
                          eta=0)
            else:
                px.update(running=False, error='转码失败')
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        except Exception as e:
            px.update(running=False, error=str(e)[:200])

    threading.Thread(target=work, daemon=True).start()


# ---------------- 片段导出 / 剪贴板 ----------------
def clip_path_of(path, a, e2):
    root = project_dir()
    if not root:
        raise RuntimeError('还没有打开项目：片段只能导出到项目文件夹')
    outdir = os.path.join(root, 'rallies')
    os.makedirs(outdir, exist_ok=True)
    name = '%s_%05.1f-%05.1f.mp4' % (
        os.path.splitext(os.path.basename(path))[0], a, e2)
    return outdir, os.path.join(outdir, name)


def _pcm16(path, start, dur):
    """从视频里取一段 16 kHz 单声道 PCM（float32），用于多轨音频对齐。

    ★ aresample=async=1:first_pts=0 不能省：手机录的视频里音轨常比画面晚开始
    （annot_test 的第二视频晚了 0.38 s，ffprobe 的 audio start_time=0.379896，
    整片 4822.10 s 而音轨只有 4821.71 s）。不加这句，ffmpeg 会直接从「第一个有声
    音的采样」开始给，第 0 个采样其实对应视频的 0.38 s，于是对齐结果系统性地早
    0.38 s —— 用起来就是「按了对齐还差半个身位」。加上之后第 0 个采样严格等于
    start，开头的缺口用静音补齐（实测取 1.0 s 得到 0.997 s，前 0.38 s 是 0）。
    """
    import numpy as np
    cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error',
           '-ss', '%.3f' % max(0.0, float(start)), '-t', '%.3f' % float(dur),
           '-i', path, '-vn', '-ac', '1', '-ar', '16000',
           '-af', 'aresample=async=1:first_pts=0',
           '-f', 's16le', '-']
    r = subprocess.run(cmd, capture_output=True, timeout=180,
                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    a = np.frombuffer(r.stdout or b'', dtype='<i2').astype(np.float32) / 32768.0
    # 解码失败时把 ffmpeg 的话带出去，别只说「音频太短」让人猜
    err = ''
    if len(a) < 16000 and r.stderr:
        err = r.stderr.decode('utf-8', 'replace').strip().splitlines()[-1][:120]
    return a, err


# ---------------- 多轨音频对齐 ----------------
# 2026-12-08 夜重写：原来拿 16 kHz 原始波形逐样本做互相关，跨手机根本对不上 —
# 两台手机的麦克风、自动增益、AAC 编码都不一样，同一时刻的波形细节几乎不相关。
# annot_test 实测：正确位置的相关系数是 0.00（-0.003 ~ +0.01），整条曲线最高 0.073
# 出现在 -15.45 s，纯噪声，于是「对齐」把用户手调好的偏移直接推走 15 s。
#
# 改成比「响度的节奏」：帧级梅尔带能量（16 带，150~6800 Hz，100 帧/秒）→ 正向谱通量
# （起音强度）→ 去 1 s 局部均值 → 归一化互相关。同一份素材（开头 30 s）在这条
# 80 分钟视频的 77 个位置上一一对齐，lag 标准差 0.016 s、极差 0.06 s，峰 0.25~0.61，
# 次峰 0.12~0.20，分离得很干净。
ALIGN_FPS = 100.0
_ALIGN_FB = None


def _align_fb():
    """16 带梅尔滤波器组（150~6800 Hz），缓存起来。"""
    global _ALIGN_FB
    if _ALIGN_FB is None:
        import numpy as np
        nfft, sr, nb = 1024, 16000, 16

        def hz2mel(f):
            return 2595.0 * np.log10(1.0 + f / 700.0)

        def mel2hz(m):
            return 700.0 * (10 ** (m / 2595.0) - 1.0)
        pts = mel2hz(np.linspace(hz2mel(150.0), hz2mel(6800.0), nb + 2))
        bins = np.floor((nfft // 2 + 1) * pts / (sr / 2.0)).astype(int)
        fb = np.zeros((nb, nfft // 2 + 1), np.float32)
        for i in range(nb):
            l, c, r = bins[i], bins[i + 1], bins[i + 2]
            if c <= l:
                c = l + 1
            if r <= c:
                r = c + 1
            fb[i, l:c] = np.linspace(0, 1, c - l, endpoint=False)
            fb[i, c:r] = np.linspace(1, 0, r - c, endpoint=False)
        _ALIGN_FB = fb
    return _ALIGN_FB


def _align_onset(x):
    """帧级「起音强度」（100 帧/秒）：16 个梅尔带 log 能量的正向谱通量，扣掉 1 s 局部均值。"""
    import numpy as np
    nf, hop = 1024, 160
    fb = _align_fb()
    n = 1 + max(0, (len(x) - nf) // hop)
    win = np.hanning(nf).astype(np.float32)
    env = np.empty((n, fb.shape[0]), np.float32)
    step = 4000                       # 分批，别一次开 9000×1024 的矩阵
    i = 0
    while i < n:
        j = min(n, i + step)
        idx = np.arange(nf)[None, :] + hop * np.arange(i, j)[:, None]
        sp = np.abs(np.fft.rfft(x[idx] * win, axis=1)) ** 2
        env[i:j] = np.log(sp @ fb.T + 1e-10)
        i = j
    d = np.maximum(np.diff(env, axis=0, prepend=env[:1]), 0.0).sum(axis=1)
    # 扣 1 s 局部均值：两个机位的底噪/观众声底不一样，不扣会把整条曲线抬起
    k = 100
    cs = np.concatenate([[0.0], np.cumsum(d.astype(np.float64))])
    lo = np.maximum(np.arange(len(d)) - k, 0)
    hi = np.minimum(np.arange(len(d)) + k + 1, len(d))
    return (d - (cs[hi] - cs[lo]) / (hi - lo)).astype(np.float32)


def _align_lag(xo, yo, t0, ta, fps=ALIGN_FPS):
    """yo 在 xo 上滑动的归一化互相关。返回 (lag, peak, margin)。

    lag 是相对 ta 的秒数：xo 第 0 帧对应 A 的时刻 t0，yo 第 0 帧对应 A 的时刻 ta。
    margin = 峰 − 0.5 s 以外的次峰，用来判断「这个峰是不是唯一」。
    """
    import numpy as np
    a = xo.astype(np.float64)
    b = yo.astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    n = len(a) + len(b)
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)[:len(a)]
    cs = np.concatenate([[0.0], np.cumsum(a * a)])
    m = len(a) - len(b) + 1
    e = np.sqrt(np.maximum(cs[len(b):len(b) + m] - cs[:m], 0.0))
    e[e < 1e-6] = 1e-6
    nb = float(np.sqrt(np.sum(b * b))) or 1.0
    sc = cc[:m] / (e * nb)
    k = int(np.argmax(sc))
    frac = 0.0
    if 0 < k < m - 1:
        y0, y1, y2 = float(sc[k - 1]), float(sc[k]), float(sc[k + 1])
        den = y0 - 2 * y1 + y2
        if abs(den) > 1e-12:
            frac = 0.5 * (y0 - y2) / den
    far = max(1, int(0.5 * fps))
    sc2 = sc.copy()
    sc2[max(0, k - far):min(m, k + far + 1)] = -9.0
    second = float(sc2.max()) if m > 1 else 0.0
    return (k + frac) / fps + t0 - ta, float(sc[k]), float(sc[k]) - second


def _align_pair(a, bb, t, win, q, dur):
    """B 的 [q, q+dur] 在 A 的 [t+q-win, t+q+win] 里找。返回 (lag, peak, margin)。

    取不到足够的音频时抛 ValueError（消息里带实际长度，前端会原样显示）。
    """
    ta = t + q                              # 这一段在 A 里大致对应的时刻
    t0 = max(0.0, ta - win)
    # ★ 搜索窗必须真的是 [t-win, t+win]：只写 dur+2*win 的话，ta < win 时 t0 被夹到 0，
    #   多出来的长度全落在后面（变成「往后搜 2*win」），lag 能返回 36 s 这种超窗值。
    need = (ta + win - t0) + dur
    x, ex = _pcm16(a, t0, need)
    y, ey = _pcm16(bb, q, dur)
    if len(x) < 16000 * 3 or len(y) < 16000 * 3:
        raise ValueError('音频太短：主视频 %.1f 秒、这条轨道 %.1f 秒（各需 3 秒以上）%s%s'
                         % (len(x) / 16000.0, len(y) / 16000.0,
                            ('；' + ex) if ex else '', ('；' + ey) if ey else ''))
    xo = _align_onset(x)
    yo = _align_onset(y)
    if len(yo) < 200 or len(xo) < len(yo) + 50:
        raise ValueError('音频太短，抽不出足够的特征帧（%.1f 秒 / %.1f 秒）'
                         % (len(xo) / ALIGN_FPS, len(yo) / ALIGN_FPS))
    return _align_lag(xo, yo, t0, ta)


def encode_clip(path, a, e2):
    """导出 [a, e2] 片段为微信可直接发送的 H.264/AAC mp4，带进度"""
    outdir, out = clip_path_of(path, a, e2)
    dur = max(0.3, e2 - a)
    clip = clip_of(path)
    with CLIP_LOCK:
        clip.update(running=True, progress=0.0, path=None, error=None,
                    name=os.path.basename(out), key=(path, a, e2), cached=False)

    def run(cmd):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, bufsize=1)
        for line in p.stdout:
            if line.startswith('out_time_us=') or line.startswith('out_time_ms='):
                try:
                    us = int(line.split('=')[1])
                    with CLIP_LOCK:
                        clip['progress'] = max(clip['progress'],
                                               min(0.99, us / 1e6 / dur))
                except Exception:
                    pass
        err = p.stderr.read() if p.stderr else ''
        p.wait()
        return p.returncode, err

    base = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-nostats',
            '-ss', '%.2f' % a, '-t', '%.2f' % dur, '-i', path,
            '-vf', 'scale=-2:720:flags=fast_bilinear', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart',
            '-progress', 'pipe:1', out]
    rc, err = run(base[:16] + ['-c:v', 'h264_qsv', '-global_quality', '24'] + base[16:])
    if rc != 0:
        rc, err = run(base[:16] + ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22'] + base[16:])
    if rc != 0 or not os.path.exists(out):
        raise RuntimeError((err or '导出失败').strip()[:200])
    with CLIP_LOCK:
        clip.update(path=out, progress=1.0, running=False, error=None)
    return out, outdir


def multi_canvas(lay):
    """多轨导出的画布尺寸。默认「手机竖屏全屏」1080×1920，前端可以传别的。"""
    lay = lay or {}
    try:
        w = int(lay.get('outW') or MULTI_W)
        h = int(lay.get('outH') or MULTI_H)
    except (TypeError, ValueError):
        w, h = MULTI_W, MULTI_H
    w = max(320, min(1920, w)) & ~1
    h = max(240, min(1920, h)) & ~1
    return w, h


def clip_path_multi(path, a, e2, n, size=''):
    """多轨合集的输出路径。size 形如 '1080x1920'，写进文件名：

    导出画布变了（以前照抄浏览器那块的横屏比例）必须换名字 —— api_clip_start 判缓存
    只看「文件名 + 源视频 mtime」，名字不变的话同区间的旧版片子会被当成缓存直接返回，
    改完导出还是老画面，看着像没生效。
    """
    root = project_dir()
    if not root:
        raise RuntimeError('还没有打开项目：片段只能导出到项目文件夹')
    outdir = os.path.join(root, 'rallies')
    os.makedirs(outdir, exist_ok=True)
    name = '%s_%05.1f-%05.1f_m%d%s.mp4' % (
        os.path.splitext(os.path.basename(path))[0], a, e2, n,
        ('_' + size) if size else '')
    return outdir, os.path.join(outdir, name)


def encode_clip_multi(spec):
    """多轨合并导出：几个机位的画面按布局并列、声音混在一起。

    spec = {main, start, end(时间轴时间), tracks:[{path,offset,crop[w,h 归一化],muted,w,h,hasAudio}],
            layout:{outW,outH,cells:[[x,y,w,h]...]}}
    画面：每轨先按场地裁剪框 crop，再 contain 到自己的格子（黑边填充），最后 overlay 到黑底。
    布局固定（回合起点那一刻的布局），中途不切换。
    """
    tracks = [t for t in (spec.get('tracks') or [])[:MAX_TRACKS]
              if isinstance(t, dict) and t.get('path') and os.path.isfile(t['path'])]
    if len(tracks) < 2:
        raise RuntimeError('多轨导出至少需要两路视频')
    # 有没有声音要按文件实际内容判：state 里的旧条目没有 aud 字段、前端会兜底成「有声音」，
    # 真没音轨的片子会让 filter_complex 里 [i:a] 指向不存在的流，整段导出直接失败。
    for t in tracks:
        try:
            t['hasAudio'] = bool(probe(t['path']).get('has_audio'))
        except Exception:
            pass
    try:
        start = float(spec.get('start') or 0)
        end = float(spec.get('end') or 0)
    except (TypeError, ValueError):
        raise RuntimeError('导出区间无效')
    dur = max(0.3, end - start)
    lay = spec.get('layout') or {}
    out_w, out_h = multi_canvas(lay)
    cells = lay.get('cells') or []
    if len(cells) < len(tracks):
        # 兜底（前端一定会带 layout）：一列竖排、等高 —— 竖屏画布下 pickLayout 基本都选这个
        chh = (out_h // len(tracks)) & ~1
        cells = [[0, i * chh, out_w, chh] for i in range(len(tracks))]

    main = spec.get('main') or tracks[0]['path']
    outdir, out = clip_path_multi(main, start, end, len(tracks),
                                  '%dx%d' % (out_w, out_h))
    clip = clip_of(main)
    with CLIP_LOCK:
        clip.update(running=True, progress=0.0, path=None, error=None,
                    name=os.path.basename(out), key=('multi', start, end), cached=False)

    inputs = []
    for t in tracks:
        off = float(t.get('offset') or 0)
        ls = start - off
        seek = max(0.0, ls)
        extra = max(0.0, -ls)          # 这一轨在回合开始时还没开始 → 前补黑屏
        inputs += ['-ss', '%.3f' % seek, '-t', '%.3f' % (dur + extra), '-i', t['path']]

    parts = []
    for i, t in enumerate(tracks):
        off = float(t.get('offset') or 0)
        ls = start - off
        cx, cy, cw, chh = cells[i]
        cw = max(16, int(cw)) & ~1
        chh = max(16, int(chh)) & ~1
        chain = []
        crop = t.get('crop')
        W, H = int(t.get('w') or 0), int(t.get('h') or 0)
        if isinstance(crop, (list, tuple)) and len(crop) == 4 and W > 2 and H > 2:
            x = max(0, int(round(float(crop[0]) * W)) & ~1)
            y = max(0, int(round(float(crop[1]) * H)) & ~1)
            w2 = max(16, int(round(float(crop[2]) * W)) & ~1)
            h2 = max(16, int(round(float(crop[3]) * H)) & ~1)
            w2 = min(w2, (W - x) & ~1)
            h2 = min(h2, (H - y) & ~1)
            if w2 >= 16 and h2 >= 16:
                chain.append('crop=%d:%d:%d:%d' % (w2, h2, x, y))
        if ls < -0.01:
            chain.append('tpad=start_duration=%.3f:start_mode=add:color=black' % (-ls))
        chain.append('scale=%d:%d:force_original_aspect_ratio=decrease:flags=fast_bilinear'
                     % (cw, chh))
        chain.append('pad=%d:%d:(ow-iw)/2:(oh-ih)/2:color=black' % (cw, chh))
        chain.append('setsar=1')
        parts.append('[%d:v]%s[v%d]' % (i, ','.join(chain), i))

    parts.append('color=c=black:s=%dx%d:r=25:d=%.3f[bg]' % (out_w, out_h, dur))
    prev = 'bg'
    for i, t in enumerate(tracks):
        cx, cy = int(cells[i][0]), int(cells[i][1])
        parts.append('[%s][v%d]overlay=%d:%d:shortest=1[o%d]' % (prev, i, cx, cy, i))
        prev = 'o%d' % i

    alabels = []
    for i, t in enumerate(tracks):
        if t.get('muted'):
            continue
        if t.get('hasAudio') is False:
            continue
        off = float(t.get('offset') or 0)
        ls = start - off
        if ls < -0.01:
            ms = int(round(-ls * 1000))
            parts.append('[%d:a]adelay=%d|%d[ad%d]' % (i, ms, ms, i))
            alabels.append('[ad%d]' % i)
        else:
            alabels.append('[%d:a]' % i)
    if alabels:
        parts.append('%samix=inputs=%d:duration=longest:normalize=0:dropout_transition=0,'
                     'apad[aout]' % (''.join(alabels), len(alabels)))

    def build(codec_args):
        cmd = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error', '-nostats'] + inputs + [
            '-filter_complex', ';'.join(parts), '-map', '[%s]' % prev]
        if alabels:
            cmd += ['-map', '[aout]']
        cmd += ['-t', '%.3f' % dur] + codec_args + [
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            '-progress', 'pipe:1', out]
        return cmd

    def run(cmd):
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, bufsize=1, errors='ignore')
        for line in p.stdout:
            if line.startswith('out_time_us=') or line.startswith('out_time_ms='):
                try:
                    us = int(line.split('=')[1])
                    with CLIP_LOCK:
                        clip['progress'] = max(clip['progress'],
                                               min(0.99, us / 1e6 / dur))
                except Exception:
                    pass
        err = p.stderr.read() if p.stderr else ''
        p.wait()
        return p.returncode, err

    rc, err = run(build(['-c:v', 'h264_qsv', '-global_quality', '24',
                         '-c:a', 'aac', '-b:a', '160k']))
    if rc != 0:
        rc, err = run(build(['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '22',
                             '-c:a', 'aac', '-b:a', '160k']))
    if rc != 0 or not os.path.exists(out):
        with CLIP_LOCK:
            clip.update(running=False, error=(err or '导出失败').strip()[:200], path=None)
        raise RuntimeError((err or '导出失败').strip()[:200])
    with CLIP_LOCK:
        clip.update(path=out, progress=1.0, running=False, error=None)
    return out, outdir


def copy_file_to_clipboard(paths):
    """把一个/多个文件写入 Windows 剪贴板（CF_HDROP），可直接粘贴到微信。
    路径用 JSON+base64 传参，避免中文/空格/引号乱码。"""
    if isinstance(paths, (str, bytes)):
        paths = [paths]
    files = [os.path.abspath(p) for p in (paths or []) if p and os.path.exists(p)]
    if not files:
        return False, '没有可复制的文件'
    b64 = base64.b64encode(json.dumps(files, ensure_ascii=False).encode('utf-8')).decode('ascii')
    ps = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "$j=[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('%s'))|ConvertFrom-Json;"
        "for($i=0;$i -lt 6;$i++){"
        " try{$c=New-Object System.Collections.Specialized.StringCollection;"
        " foreach($p in $j){[void]$c.Add([string]$p)};"
        " [System.Windows.Forms.Clipboard]::SetFileDropList($c);"
        " [Console]::Out.WriteLine('OK');exit 0"
        " }catch{Start-Sleep -Milliseconds 150}};"
        "[Console]::Out.WriteLine('FAIL:'+$Error[0].Exception.Message)" % b64
    )
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', ps],
                           capture_output=True, text=True, timeout=60,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        out = (r.stdout or '').strip()
        if 'OK' in out:
            return True, ''
        return False, (out or (r.stderr or '').strip() or '复制失败')[:200]
    except Exception as e:
        return False, str(e)[:200]


# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    server_version = 'BadmintonRally/1.0'

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False, default=float).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except Exception:
            pass

    def _body(self):
        n = int(self.headers.get('Content-Length') or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode('utf-8'))
        except Exception:
            return {}

    def _q_path(self, q):
        """请求里带的视频路径；老页面没带就退回「最后打开的那个」。"""
        p = (q.get('path') or [''])[0] if q else ''
        return p or CURRENT.get('path')

    def _b_path(self, b):
        p = (b or {}).get('path') or ''
        return p or CURRENT.get('path')

    # ---- 一期：请求必须属于当前项目 + 当前视频（§8.3） ----
    def _scope_guard(self, path='', proj='', fp=''):
        """核对请求所属的项目与视频指纹；不匹配返回 (json, code)，匹配返回 None。

        只校验、不改路径：项目按项目文件路径比，视频按当前项目任一轨道比，
        指纹按前 1 MB 的 sha1 比。请求没带就只做能做的检查（老页面不至于全废）。
        """
        with PROJ_LOCK:
            ppath = PROJECT['path']
            main = PROJECT['main']
        if not ppath:
            return ({'ok': False,
                     'error': '还没有打开项目：数据只允许写进项目文件夹，已拒绝'}, 409)
        if proj:
            try:
                same = (os.path.normcase(os.path.abspath(str(proj))) ==
                        os.path.normcase(os.path.abspath(ppath)))
            except Exception:
                same = False
            if not same:
                return ({'ok': False,
                         'error': '请求属于另一个项目（%s），当前打开的是（%s），已拒绝'
                                  % (proj, ppath),
                         'current': ppath}, 409)
        p = str(path or '')
        if p:
            pn = os.path.normcase(os.path.abspath(p))
            allowed = {os.path.normcase(os.path.abspath(q))
                       for q in project_track_paths() if q}
            if pn not in allowed:
                return ({'ok': False,
                         'error': '请求的视频不属于当前项目（%s），已拒绝' % p}, 409)
            if fp:
                cur = video_fp(p)
                if not cur or str(fp) != cur['hash']:
                    return ({'ok': False,
                             'error': '请求的视频指纹与当前视频对不上（记录 %s，现在 %s），已拒绝'
                                      % (str(fp)[:8], str((cur or {}).get('hash') or '')[:8])}, 409)
        elif fp:
            cur = video_fp(main) if main else None
            if not cur or str(fp) != cur['hash']:
                return ({'ok': False,
                         'error': '请求的视频指纹与当前项目主视频对不上，已拒绝'}, 409)
        return None

    # ---- 静态文件 / 视频流 ----
    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == '/api/state':
            return self.api_state(q)
        if u.path == '/api/project':
            return self.api_project_info()
        if u.path == '/api/detect/status':
            return self.api_detect_status(q)
        if u.path == '/api/friend':
            return self.api_friend(q)
        if u.path == '/api/friend_rallies':
            return self.api_friend_rallies(q)
        if u.path == '/api/signal':
            return self.api_signal(q)
        if u.path == '/api/vhit':
            return self.api_vhit(q)
        if u.path == '/api/ground':
            return self.api_ground(q)
        if u.path == '/api/pose_exp':
            return self.api_pose_exp(q)
        if u.path == '/api/pose_scan/status':
            return self.api_pose_scan_status(q)
        if u.path == '/api/pose_scan/data':
            return self.api_pose_scan_data(q)
        if u.path == '/api/spec':
            return self.api_spec(q)
        if u.path == '/api/proxy/status':
            p = self._q_path(q)
            return self._json(dict(proxy_of(p)) if p else
                              {'running': False, 'progress': 0.0, 'path': None,
                               'error': None, 'token': None, 'eta': 0,
                               'started': 0.0, 'dur': 0.0})
        if u.path == '/api/clip/status':
            p = self._q_path(q)
            return self._json(dict(clip_of(p)) if p else
                              {'running': False, 'progress': 0.0, 'path': None,
                               'error': None, 'name': None, 'key': None, 'cached': False})
        if u.path == '/api/manual/export':
            _g = self._scope_guard(self._q_path(q), (q.get('proj') or [''])[0],
                                   (q.get('fp') or [''])[0])
            if _g:
                return self._json(_g[0], _g[1])
            return self.api_export_manual(q)
        if u.path == '/api/thumb':
            return self.api_thumb(q)
        if u.path == '/api/identity_labels':
            _g = self._scope_guard('', (q.get('proj') or [''])[0],
                                   (q.get('fp') or [''])[0])
            if _g:
                return self._json(_g[0], _g[1])
            return self.api_identity_labels_get(q)
        if u.path == '/api/idlabel/status':
            _g = self._scope_guard('', (q.get('proj') or [''])[0],
                                   (q.get('fp') or [''])[0])
            if _g:
                return self._json(_g[0], _g[1])
            return self.api_idlabel_status(q)
        if u.path == '/api/track/pick':
            return self.api_track_pick()
        if u.path == '/api/slowaudio/status':
            tok = (q.get('token') or [''])[0]
            path = TOKENS.get(tok)
            try:
                rate = float((q.get('rate') or ['0.25'])[0] or 0.25)
            except (TypeError, ValueError):
                rate = 0.25
            variant = slow_variant_key((q.get('variant') or ['crisp'])[0])
            ready = slow_audio_ready(path, rate, variant)
            err = ''
            if path:
                st = slow_state(slow_audio_file(path, rate, variant))
                with SLOW_LOCK:
                    err = st['error']
            return self._json(dict(ready=bool(ready), error=err,
                                   url=('/api/slowaudio?token=' + quote(tok) +
                                        '&rate=' + str(rate) +
                                        '&variant=' + quote(variant)) if ready else ''))
        if u.path == '/api/slowaudio':
            tok = (q.get('token') or [''])[0]
            path = TOKENS.get(tok)
            try:
                rate = float((q.get('rate') or ['0.25'])[0] or 0.25)
            except (TypeError, ValueError):
                rate = 0.25
            variant = slow_variant_key((q.get('variant') or ['crisp'])[0])
            f = slow_audio_file(path, rate, variant) if path else ''
            if not f or not os.path.isfile(f):
                self.send_error(404, 'slow audio not ready')
                return
            return self.serve_file(f, stream=True)
        if u.path == '/video':
            tok = (q.get('token') or [''])[0]
            path = TOKENS.get(tok)
            if not path or not os.path.isfile(path):
                self.send_error(404, 'video token invalid')
                return
            return self.serve_file(path, stream=True)
        if u.path in ('/', ''):
            return self.serve_file(os.path.join(ROOT, 'index.html'))
        if u.path.startswith('/api/'):
            return self._json({'error': 'not found'}, 404)
        rel = unquote(u.path).lstrip('/').replace('/', os.sep)
        path = os.path.join(ROOT, rel)
        # 二期：项目数据目录不再从程序目录读（§8.2）。
        # 前端仍按 `/sig/idlabel_<变体>/<帧>_<号>.jpg` 要图，所以先按老位置映射，
        # 映射不到再按「项目文件夹 + 同样的相对路径」找 —— 只认项目文件夹。
        if rel.split(os.sep)[0].lower() in (
                'sig', 'labels', 'cache', 'manual_labels', 'rallies', 'state_backups'):
            path = use_proj(path)
            if not path:
                root = project_dir()
                cand = os.path.join(root, rel) if root else ''
                path = cand if cand and os.path.isfile(cand) else ''
        if not path or not os.path.isfile(path):
            self.send_error(404)
            return
        return self.serve_file(path)

    def do_POST(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        b = self._body()
        if not isinstance(b, dict):
            b = {}
        # 一期止血：这些写接口必须先过「项目 + 视频指纹」核对（§8.3）
        # 项目自身的 new/open/save 等不在此列 —— 它们就是用来定义当前项目的。
        _scoped_post = {
            '/api/state', '/api/manual', '/api/auto/clear',
            '/api/detect/start', '/api/detect/playhead', '/api/detect/retarget',
            '/api/detect/pause', '/api/detect/stop',
            '/api/pose_tracks/dump', '/api/pose_scan/start', '/api/pose_scan/clear',
            '/api/identity_labels/save',
            '/api/court/detect', '/api/align', '/api/proxy/build',
            '/api/clip', '/api/clip/start',
            '/api/track/remove', '/api/track/reorder',
        }
        if u.path in _scoped_post:
            _g = self._scope_guard(b.get('path') or '', b.get('proj') or '',
                                   b.get('fp') or '')
            if _g:
                return self._json(_g[0], _g[1])
        if u.path == '/api/pose_tracks/dump':
            return self.api_pose_tracks_dump(b)
        if u.path == '/api/pose_scan/start':
            return self.api_pose_scan_start(b)
        if u.path == '/api/pose_scan/clear':
            return self.api_pose_scan_clear(b)
        if u.path == '/api/identity_labels/save':
            return self.api_identity_labels_save(b)
        if u.path == '/api/open':
            return self.api_open(b)
        if u.path == '/api/project/new':
            return self.api_project_new(b)
        if u.path == '/api/project/video':
            return self.api_project_addvideo(b)
        if u.path == '/api/project/open':
            return self.api_project_open(b)
        if u.path == '/api/project/save':
            return self.api_project_save(b)
        if u.path == '/api/project/close':
            return self.api_project_close()
        if u.path == '/api/project/rename':
            return self.api_project_rename(b)
        if u.path == '/api/project/recent':
            return self.api_project_recent(b)
        if u.path == '/api/project/gather':
            return self.api_project_gather(b)
        if u.path == '/api/state':
            return self.api_save_state(b)
        if u.path == '/api/track/remove':
            return self.api_track_remove(b)
        if u.path == '/api/track/reorder':
            return self.api_track_reorder(b)
        if u.path == '/api/detect/start':
            return self.api_detect_start(b)
        if u.path == '/api/detect/playhead':
            return self.api_detect_playhead(b)
        if u.path == '/api/detect/retarget':
            return self.api_detect_retarget(b)
        if u.path == '/api/detect/pause':
            return self.api_detect_pause(b)
        if u.path == '/api/detect/stop':
            return self.api_detect_stop(b)
        if u.path == '/api/auto/clear':
            return self.api_clear_auto(b)
        if u.path == '/api/manual':
            return self.api_manual(b)
        if u.path == '/api/court/detect':
            return self.api_court_detect(b)
        if u.path == '/api/align':
            return self.api_align(b)
        if u.path == '/api/slowaudio/build':
            tok = b.get('token') or ''
            path = TOKENS.get(tok)
            try:
                rate = float(b.get('rate') or 0.25)
            except (TypeError, ValueError):
                rate = 0.25
            if not path:
                return self._json({'ok': False, 'error': 'token 无效'})
            variant = slow_variant_key(b.get('variant') or 'crisp')
            start_slow_audio(path, rate, variant)
            return self._json(dict(ok=True, ready=slow_audio_ready(path, rate, variant)))
        if u.path == '/api/proxy/build':
            return self.api_proxy_build(b)
        if u.path == '/api/clip':
            return self.api_clip(b)
        if u.path == '/api/clip/start':
            return self.api_clip_start(b)
        if u.path == '/api/clipboard':
            return self.api_clipboard(b)
        if u.path == '/api/reveal':
            return self.api_reveal(b)
        return self._json({'error': 'not found'}, 404)

    # ---- 具体 API ----
    def api_open(self, b):
        """老接口：直接打开一条视频（只剩脚本和「项目已开」的内部恢复在用）。

        ★ 2026-12-10 用户定方案二：视频只能在项目里打开 —— 已经归属某个项目的
        视频，这里一律拒绝并让他去开那个项目，绝不装出「项目关着、视频开着」
        的孤儿状态（那种状态一改就 409，等于先弄坏再骂人）。
        当前项目自己的主视频不受影响（project_owns 为真，走不到下面的拒绝）。
        """
        path = b.get('path')
        err = ''
        if not path:
            path, err = self.ask_video()
        if not path or not os.path.isfile(path):
            return self._json({'cancelled': True, 'error': err})
        path = os.path.abspath(path)
        # ★ 方案二（彻底版）：视频只能在项目里打开。这里不看归属登记表灵不灵，
        #   只看「当前开着的项目是不是它」—— 不是就直接拒绝。登记表只用来把
        #   提示语说得好听一点（能报出项目名）。页面上已经没有「打开视频」入口，
        #   这条路的合法用途只剩「项目已开、把现场装回来」。
        if not project_owns(path):
            _ow = owner_of(path)
            hint = ('项目「%s」' % recent_stem(_ow)) if _ow else '它所属的项目'
            return self._json({'cancelled': True,
                'error': '视频只能在项目里打开：请用「文件 → 打开项目」打开%s' % hint,
                'owner': _ow})
        return self._json(self._open_video(path))

    def _open_video(self, path):
        """把视频装进来并返回整份状态（api_open / 项目新建 / 项目打开共用）。"""
        path = os.path.abspath(path)
        CURRENT['path'] = path
        # 这个视频第一次打开时建一份自己的播放头 / 调度状态；
        # 已经打开过（另一个标签页正在用）就保持原样，不能把别人的进度清零。
        play_of(path)
        sup_of(path)
        with STATE_LOCK:
            STATE['__last__'] = path
        save_state()
        info = probe(path)
        st = get_state(path)
        tok = token_for(path)
        proxy_path = _locate('proxy', path)
        proxy_token = token_for(proxy_path) if proxy_path and os.path.exists(proxy_path) else None
        gi = gap_info(path)
        with STATE_LOCK:
            state_out = dict(time=st.get('time', 0), viewStart=st.get('viewStart', 0),
                             viewSpan=st.get('viewSpan', 0), manual=st['manual'],
                             auto=st['auto'], detectedUntil=st.get('detectedUntil', 0),
                             hits=st['hits'], neg_hits=st['neg_hits'], auto_hits=st['auto_hits'],
                             landings=st['landings'],
                             auto_lands=st.get('auto_lands') or [],
                             shoe_cont=st.get('shoe_cont') or [],
                             shoe_burst=st.get('shoe_burst') or [],
                             footstep=st.get('footstep') or [],
                             auto_shoe_cont=st.get('auto_shoe_cont') or [],
                             auto_shoe_burst=st.get('auto_shoe_burst') or [],
                             auto_footstep=st.get('auto_footstep') or [],
                             vhit_manual=st.get('vhit_manual') or [],
                             hits_audible=st.get('hits_audible') or [],
                             man_events=st.get('man_events') or [],
                             coverage=st.get('coverage') or [],
                             coverage_motion=st.get('coverage_motion') or [],
                             coverage_seg=st.get('coverage_seg') or [],
                             court=st.get('court') or None,
                             ui=st.get('ui') or {},
                             tracks=[dict(_t, token=token_for(_t['path']))
                                     for _t in normalize_tracks(st, path)])
        return dict(cancelled=False, path=path, name=os.path.basename(path),
                    token=tok, video=info, playable=playable(info), state=state_out,
                    gaps=gi['gaps'], covered=gi['covered'],
                    # 归属某个项目时：标注只在项目文件里，app_state 这条是空的（§46）
                    owner=owner_of(path),
                    proxyToken=proxy_token, project=project_info())

    def ask_video(self, title='选择羽毛球视频'):
        """用 Windows 原生文件对话框选视频（不依赖 tkinter，可置顶显示）。
        返回 (路径, 错误信息)；用户取消时两者都为空。"""
        # 对话框只可能出现在服务器这台机器的屏幕上，远程客户端点了会一直等
        if not is_local_addr(self.client_address[0]):
            return '', ('「打开视频」的文件对话框只会弹在运行服务的电脑（%s）上。'
                        '请在 %s 上打开一次视频，之后其他设备访问会自动载入同一个视频。'
                        % (host_name() or '本机', host_name() or '本机'))
        ps = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "$f=New-Object System.Windows.Forms.Form;"
            "$f.TopMost=$true;$f.ShowInTaskbar=$false;"
            "$f.WindowState=[System.Windows.Forms.FormWindowState]::Minimized;"
            "$d=New-Object System.Windows.Forms.OpenFileDialog;"
            "$d.Title='%s';"
            "$d.Filter='视频|*.mp4;*.mov;*.mkv;*.avi;*.m4v;*.ts|所有文件|*.*';"
            "if($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK)"
            "{[Console]::Out.WriteLine($d.FileName)};"
            "$f.Dispose()"
        ) % str(title).replace("'", "''")
        try:
            r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', ps],
                               capture_output=True, text=True, timeout=900,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if r.returncode != 0:
                msg = (r.stderr or '打开文件对话框失败').strip()
                return '', msg[:300]
            lines = [l.strip() for l in (r.stdout or '').splitlines() if l.strip()]
            return (lines[-1] if lines else ''), ''
        except Exception as e:
            return '', '打开文件对话框失败：%s' % e

    # ---- 项目 ----
    def ask_path_dialog(self, title, filt, save=False, filename=''):
        """Windows 原生「打开 / 保存」文件对话框（项目文件用）。返回 (路径, 错误)。"""
        if not is_local_addr(self.client_address[0]):
            return '', ('文件对话框只会弹在运行服务的电脑（%s）上，请在那台电脑上操作。'
                        % (host_name() or '本机'))
        if save:
            dlg = ("$d=New-Object System.Windows.Forms.SaveFileDialog;"
                   "$d.Title='%s';$d.Filter='%s';$d.AddExtension=$true;"
                   "$d.FileName='%s';") % (str(title).replace("'", "''"),
                                           str(filt).replace("'", "''"),
                                           str(filename).replace("'", "''"))
        else:
            dlg = ("$d=New-Object System.Windows.Forms.OpenFileDialog;"
                   "$d.Title='%s';$d.Filter='%s';") % (str(title).replace("'", "''"),
                                                       str(filt).replace("'", "''"))
        ps = ("Add-Type -AssemblyName System.Windows.Forms;"
              "$f=New-Object System.Windows.Forms.Form;"
              "$f.TopMost=$true;$f.ShowInTaskbar=$false;"
              "$f.WindowState=[System.Windows.Forms.FormWindowState]::Minimized;"
              + dlg +
              "if($d.ShowDialog($f) -eq [System.Windows.Forms.DialogResult]::OK)"
              "{[Console]::Out.WriteLine($d.FileName)};"
              "$f.Dispose()")
        try:
            r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', ps],
                               capture_output=True, text=True, timeout=900,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if r.returncode != 0:
                return '', (r.stderr or '打开文件对话框失败').strip()[:300]
            lines = [l.strip() for l in (r.stdout or '').splitlines() if l.strip()]
            return (lines[-1] if lines else ''), ''
        except Exception as e:
            return '', '打开文件对话框失败：%s' % e

    def ask_project(self):
        return self.ask_path_dialog(
            '打开项目', 'TrackNet 项目|*.tnproj.json;*.json|所有文件|*.*')

    def ask_project_save(self, name='新项目', title='项目另存为'):
        base = (name or '新项目').replace('/', '_').replace('\\', '_')
        if not base.lower().endswith(PROJECT_EXT):
            base += PROJECT_EXT
        return self.ask_path_dialog(title, 'TrackNet 项目|*' + PROJECT_EXT,
                                    save=True, filename=base)

    def api_project_info(self):
        return self._json(project_info())

    def _kill_job_of(self, path):
        """换项目前把旧项目的机标作业停掉（不同视频的作业互不影响，但别让它空转）。"""
        if not path:
            return
        j = job_of(path)
        if j and not j._finished:
            try:
                kill_job(j)
            except Exception:
                pass

    def api_project_new(self, b):
        """新建项目 = 建一个**空的项目文件**（视频随后用「添加视频」放进来）。

        b.video 直接给了主视频就一步到位（脚本 / 老习惯），此时没给 b.path 的话
        项目文件暂时为空，等第一次保存再落盘 —— 那是唯一还需要「未保存」状态的地方。
        """
        video = str(b.get('video') or '')
        dest = str(b.get('path') or '')
        err = ''
        with PROJ_LOCK:
            old_main, old_path = PROJECT['main'], PROJECT['path']
        if old_path:                        # 换项目前把旧项目落一次盘（空项目也要写）
            project_write(old_path, force=True)
        if old_main:
            self._kill_job_of(old_main)

        if not dest and not video:
            dest, err = self.ask_project_save('新项目', '新建项目：项目文件存到哪')
            if not dest:
                return self._json({'cancelled': True, 'error': err})
        if dest and not dest.lower().endswith('.json'):
            dest += PROJECT_EXT
        if dest:
            dest = os.path.abspath(dest)
        if video and not os.path.isfile(video):
            return self._json({'cancelled': True, 'error': '视频找不到：%s' % video})
        # ★ 同一视频可以进不同项目：两个项目各存一份，是隔离不是副本（任务书 §2）。
        #   所以这里**不拦归属** —— 归属只在「关闭项目后直接打开视频」时才有歧义，
        #   那件事由 /api/open 一律拒绝来管（§48）。

        with PROJ_LOCK:
            PROJECT.update(path=dest, name=recent_stem(dest) or '新项目',
                           main=os.path.abspath(video) if video else '',
                           ui={}, created=time.strftime('%Y-%m-%d %H:%M:%S'),
                           dirty=not dest, saved_at=0.0)
        proj_map_build(dest, None)     # 新项目还没有 assets：表清空，全部走老位置
        out = {}
        if video:
            st = get_state(os.path.abspath(video))
            out['had_data'] = bool((st.get('manual') or []) or (st.get('auto') or [])
                                   or (st.get('man_events') or []) or (st.get('hits') or []))
            # ★ 新项目从空白开始：内存里这条视频的标注先清掉（旧项目已在上面的
            #   project_write 落盘，不会丢）。「原来有数据」只用来给前端一句提示。
            state_reset(os.path.abspath(video))
            out = dict(out, **self._open_video(os.path.abspath(video)))
        project_remember()
        if dest:
            ok, p, werr = project_write(dest, force=True)
            if not ok:
                return self._json({'cancelled': True, 'error': werr})
        out['project'] = project_info()
        out['created'] = True
        return self._json(out)

    def api_project_addvideo(self, b):
        """「添加视频」：空项目里放第一条视频，或给已有项目换主视频。

        视频自己的标注按路径存在 app_state 里，不会被销毁；换主视频也不搬机标
        （机标是那条视频的声音算出来的，见 CARRY_ON_MAIN_SWITCH 的注释）。
        """
        path = str(b.get('path') or '')
        err = ''
        with PROJ_LOCK:
            if not (PROJECT['path'] or PROJECT['main']):
                return self._json({'cancelled': True, 'error': '还没有打开项目'})
            old_main = PROJECT['main']
        if not path:
            path, err = self.ask_video('添加视频：选择项目的主视频')
        if not path:
            return self._json({'cancelled': True, 'error': err})
        if not os.path.isfile(path):
            return self._json({'cancelled': True, 'error': '视频找不到：%s' % path})
        path = os.path.abspath(path)
        st = get_state(path)
        had = bool((st.get('manual') or []) or (st.get('auto') or [])
                   or (st.get('man_events') or []) or (st.get('hits') or []))
        # ★ 空项目第一次放视频 / 换主视频：从空白开始，不把这条视频在别处的标注继承进来
        #   （同一个项目再选一次同一条视频不清，那是在改自己正在编辑的东西）。
        if not old_main or os.path.normcase(old_main) != os.path.normcase(path):
            state_reset(path)
        if old_main and os.path.normcase(old_main) != os.path.normcase(path):
            self._kill_job_of(old_main)
        with PROJ_LOCK:
            PROJECT.update(main=path, dirty=True)
        out = self._open_video(path)
        # 立刻把 main 写进项目文件，否则一刷新项目又变回空的
        project_write(force=True)
        out['project'] = project_info()
        out['had_data'] = had
        return self._json(out)

    def api_project_open(self, b):
        """打开项目：整份工作现场（轨道 / 开关 / 播放头 / 人标 / 机标）一起装回来。"""
        path = b.get('path') or ''
        err = ''
        if not path:
            path, err = self.ask_project()
        if not path:
            return self._json({'cancelled': True, 'error': err})
        path = os.path.abspath(path)
        try:
            j = project_read(path)
        except Exception as e:
            return self._json({'cancelled': True, 'error': str(e)[:300]})
        # 二期（§8.2）：项目里登记过数据，但项目文件夹不在 —— 明确报错，不去老位置找。
        root = os.path.splitext(path)[0]
        if (j.get('assets') or []) and not os.path.isdir(root):
            return self._json({
                'cancelled': True,
                'error': ('项目文件夹不存在：%s。数据只能在项目文件夹里，'
                          '请先把数据收拢回来再打开。' % root)}, 409)
        with PROJ_LOCK:
            old_main = PROJECT['main']
            old_path = PROJECT['path']
        if old_path and os.path.normcase(old_path) != os.path.normcase(path):
            project_write(old_path, force=True)
        if old_main and os.path.normcase(old_main) != os.path.normcase(str(j['main'])):
            self._kill_job_of(old_main)
        try:
            ver = int(j.get('version') or 1)
        except (TypeError, ValueError):
            ver = 1
        legacy = (ver < PROJECT_VER) or (str(j.get('timebase') or '') != TIMEBASE)
        try:
            main = project_apply(j, path)
        except Exception as e:
            return self._json({'cancelled': True, 'error': '装项目失败：%s' % e})
        # 空项目（还没放视频）没有可装的状态，只把项目信息带回去
        out = self._open_video(main) if main else {}
        ro = project_readonly(path)
        if legacy:
            # 老项目（第一视频时间）→ 时间轴时间：转换完立刻写回，并留一份原文件备份
            bak = path + '.bak-v%d' % ver
            try:
                if not os.path.exists(bak) and not ro:
                    shutil.copy2(path, bak)
            except Exception:
                pass
            if not ro:
                project_write(path, force=True)
            out['migrated'] = True
        else:
            # 非 legacy 不会写盘，这里补一次：打开过就算「最近打开」
            recent_push(path, main)
            # 一期（§10）：老项目还没有 assets / 指纹 ⇒ 打开时补一次（只读项目一个字节都不写）
            need = main and not ro and (not (j.get('assets') or [])
                                        or any(not str((t or {}).get('fp') or '')
                                               for t in (j.get('tracks') or [])))
            if need:
                ok, _p, werr = project_write(path, force=True)
                out['assetsAdded'] = bool(ok)
                if not ok:
                    out['assetsError'] = werr
        # §5 核对：只报告，绝不自动重算覆盖。只读项目不核对也不提示。
        if ro:
            with PROJ_LOCK:
                PROJECT['frozen'] = None
            out['assets'] = {'readonly': True, 'ok': True, 'items': [], 'bad': 0}
        else:
            chk = assets_check(j.get('tracks') or [], j.get('assets') or [])
            # 判「对不上」的那些记录值冻起来：之后每次自动保存都按原样写回，
            # 不然页面 3 秒后一次状态上报就把提示洗掉了（§5）。
            frozen = {'video': {}, 'asset': {}}
            for it in chk['items']:
                if it.get('level') != 'bad':
                    continue
                if it.get('what') == 'video':
                    frozen['video'][str(it.get('track'))] = str(it.get('rec') or '')
                elif it.get('what') == 'asset' and isinstance(it.get('rec'), dict):
                    frozen['asset'][_asset_key(it['rec'])] = dict(it['rec'])
            with PROJ_LOCK:
                PROJECT['frozen'] = frozen if (frozen['video'] or frozen['asset']) else None
            out['assets'] = chk
        out['project'] = project_info()
        return self._json(out)

    def api_project_save(self, b):
        with PROJ_LOCK:
            if not (PROJECT['main'] or PROJECT['path']):
                return self._json({'ok': False, 'error': '还没有打开项目'})
        name = str(b.get('name') or '').strip()
        if name:
            with PROJ_LOCK:
                PROJECT['name'] = name[:60]
        dest = str(b.get('path') or '')
        if b.get('as'):
            with PROJ_LOCK:
                dest, err = self.ask_project_save(PROJECT['name'])
            if not dest:
                return self._json({'ok': False, 'cancelled': True, 'error': err})
        if dest and not dest.lower().endswith('.json'):
            dest += PROJECT_EXT
        # ★ 另存为时「文件名就是新的项目名」：用户把 annot.tnproj.json 存成
        #   20261207.tnproj.json，标题栏必须跟着叫 20261207 —— 否则标题里还是旧名、
        #   菜单底下的路径提示却已经是新文件名，同一屏两个名字（2026-12-08 用户指出）。
        #   只想改名不改文件名的走「重命名项目」。
        if b.get('as') and dest:
            stem = os.path.basename(dest)
            low = stem.lower()
            for suf in (PROJECT_EXT, '.json'):
                if low.endswith(suf):
                    stem = stem[:-len(suf)]
                    break
            stem = stem.strip()
            if stem:
                with PROJ_LOCK:
                    PROJECT['name'] = stem[:60]
        ok, p, err = project_write(dest or None, force=True)
        info = project_info()
        return self._json({'ok': ok, 'path': p, 'name': info['name'], 'error': err,
                           'recent': info.get('recent') or []})

    def api_project_recent(self, b):
        """维护「最近打开」：del=<路径> 删一条，clear=1 清空。只动历史，不动任何项目文件。"""
        if b.get('clear'):
            recent_clear()
        elif b.get('del'):
            recent_drop(b.get('del'))
        save_state()
        return self._json({'ok': True, 'recent': recent_list()})

    def api_project_gather(self, b):
        """收拢到项目文件夹（任务书 §7）：默认只出清单，confirm=1 才真搬。

        真搬时要带回清单指纹（plan）—— 页面看到的那份清单与现在的文件对不上就拒跑，
        免得「看着 1.8 万张、动的是另一批」。
        """
        with PROJ_LOCK:
            if not (PROJECT['path'] or PROJECT['main']):
                return self._json({'ok': False, 'error': '还没有打开项目'})
            main = PROJECT['main']
        # 副轨（多机位）的数据也算这个项目的，按当前轨道的路径一起收
        others = ()
        if main:
            try:
                trs = normalize_tracks(get_state(main), main)
                others = tuple(t.get('path') for t in trs[1:])
            except Exception:
                others = ()
        if not b.get('confirm'):
            return self._json(gather_plan(others=others))
        out = gather_execute(expect=str(b.get('plan') or ''), others=others)
        if out.get('ok') and out.get('moved'):
            recent_push(PROJECT['path'], PROJECT['main'])
            save_state()
        glog('[项目] 收拢：搬 %d、复制 %d、失败 %d'
             % (out.get('moved') or 0, out.get('copied') or 0, len(out.get('fails') or [])))
        return self._json(out)

    def api_project_close(self):
        with PROJ_LOCK:
            main, had_path, name = PROJECT['main'], PROJECT['path'], PROJECT['name']
        if had_path:                          # 关之前落一次盘（空项目也要写）
            project_write(had_path, force=True)
        if main:
            self._kill_job_of(main)
        with PROJ_LOCK:
            PROJECT.update(path='', name='', main='', ui={}, created='',
                           dirty=False, saved_at=0.0)
        proj_map_build('', None)      # 二期：关了项目，「项目文件夹优先」也跟着清掉
        project_remember()
        save_state()
        return self._json({'ok': True, 'closed': name})

    def api_project_rename(self, b):
        name = str(b.get('name') or '').strip()[:60]
        with PROJ_LOCK:
            if not (PROJECT['main'] or PROJECT['path']):
                return self._json({'ok': False, 'error': '还没有打开项目'})
            PROJECT['name'] = name
        project_write(None, force=True)
        return self._json({'ok': True, 'name': name})

    def api_friend(self, q):
        """朋友的 badminton.audio_hits 识别出的击球点（按视频缓存，首次约 1~3s）"""
        path = self._q_path(q)
        if not path:
            return self._json({'hits': []})
        use_cache = (q.get('refresh') or ['0'])[0] not in ('1', 'true')
        try:
            import friend_hits
            hits = friend_hits.get(path, use_cache=use_cache)
        except Exception as e:
            return self._json({'hits': [], 'error': str(e)[:200]})
        return self._json({'hits': hits, 'n': len(hits)})

    def api_friend_rallies(self, q):
        """「朋友机标回合」轨道：朋友的 badminton 切回合算法。

        mode=classic 经典声画（10fps 运动量 + 击球声）；
        mode=two     两轮精修（TrackNet 球路 + MoveNet 姿态）。
        首次计算在后台线程跑，前端轮询本接口直到 running=false。
        """
        path = self._q_path(q)
        mode = (q.get('mode') or ['classic'])[0]
        if mode not in ('classic', 'two'):
            mode = 'classic'
        if not path:
            return self._json({'rallies': [], 'running': False, 'mode': mode,
                               'error': '没有打开视频'})
        refresh = (q.get('refresh') or ['0'])[0] in ('1', 'true')
        try:
            import friend_rally
            j = friend_rally.status(path, mode, refresh=refresh)
        except Exception as e:
            return self._json({'rallies': [], 'running': False, 'mode': mode,
                               'error': str(e)[:300]})
        j['n'] = len(j.get('rallies') or [])
        return self._json(j)

    def api_court_detect(self, b):
        path = self._b_path(b)
        if not path or not os.path.isfile(path):
            return self._json({'error': '没有打开视频'}, 400)
        try:
            t = float(b.get('time') or play_of(path).get('t') or 0)
        except (TypeError, ValueError):
            t = 0.0
        try:
            out = detect_court_lines(path, t)
        except Exception as e:
            return self._json({'error': '检测球场线失败：%s' % e}, 500)
        if out.get('error'):
            return self._json(out, 500)
        return self._json(out)

    def api_signal(self, q=None):
        """时间轴「显示信号轨道」的数据：击球声强度 + 画面运动量。

        检测时是浏览器增量拿的，刷新就没了；这里从服务端缓存读回来。
        """
        path = self._q_path(q)
        if not path:
            return self._json({'hits': [], 'motion': [], 'saved': ''})
        j = load_signal_track(path)
        j['n_hit'] = len(j.get('hits') or [])
        j['n_mot'] = len(j.get('motion') or [])
        return self._json(j)

    def api_vhit(self, q=None):
        """时间轴「击球画面」轨道：scene_hit.py 离线算好的挥拍速度分数与峰点。"""
        path = self._q_path(q)
        if not path:
            return self._json({'score': [], 'events': [], 'saved': '', 'stats': {},
                               'error': '没有打开视频'})
        j = load_vhit(path)
        j['n_pt'] = len(j.get('score') or [])
        j['n_event'] = len(j.get('events') or [])
        if not j['n_pt']:
            j['hint'] = ('还没有画面信号：运行 venv\\Scripts\\python.exe scene_hit.py '
                         '"%s" 生成' % path)
        return self._json(j)

    def api_ground(self, q=None):
        """时间轴「场地活动」轨道：俯视光流活动分 + 每帧的人（group）位置与箭头。"""
        path = self._q_path(q)
        if not path:
            return self._json({'score': [], 'groups': [], 'saved': '', 'stats': {},
                               'error': '没有打开视频'})
        j = load_ground(path)
        j['n_pt'] = len(j.get('score') or [])
        j['n_group'] = len(j.get('groups') or [])
        if not j['n_pt']:
            j['hint'] = '还没有场地活动数据：开始机标扫描后会自动生成'
        return self._json(j)

    def api_pose_exp(self, q=None):
        """10s 姿态算法对比实验数据（由 pose_exp.py 生成）。"""
        # 实验产出只认项目文件夹的 exp/（pose_exp.py 现在写这里），不回退程序目录。
        root = project_dir()
        f = os.path.join(root, 'exp', 'pose_exp_results.json') if root else ''
        if not f or not os.path.exists(f):
            return self._json({'ok': False, 'error': '还没有实验数据，先运行 pose_exp.py'})
        try:
            with open(f, encoding='utf-8') as fh:
                j = json.load(fh)
            j['ok'] = True
            return self._json(j)
        except Exception as e:
            return self._json({'ok': False, 'error': str(e)})

    # ---- 机标菜单「人形检测」（2026-12-10） ----
    def api_pose_scan_start(self, b):
        """开始人形检测：按区间扫原始分辨率画面，跑 640+320 / 640+256 两个变体。

        body: {path?, from?, to?}  起止秒留空 = 整条视频。一条视频同时只允许一个作业。
        不碰击球 / 回合 / 信号轨道，也不碰 app_state —— 只写 posescan 文件。
        """
        path = self._b_path(b)
        if not path or not os.path.isfile(path):
            return self._json({'ok': False, 'error': '没有打开视频'}, 400)
        with POSE_JOB_LOCK:
            old = POSE_JOBS.get(key_of(path))
            if old and not old.done and not old.stopped:
                return self._json({'ok': False, 'error': '人形检测已经在跑'}, 409)
        info = probe(path) or {}
        dur = float(info.get('duration') or 0.0)
        if dur <= 0.1:
            return self._json({'ok': False, 'error': '视频时长读不出来'}, 400)
        try:
            a = float(b.get('from')) if b.get('from') not in (None, '') else 0.0
            e = float(b.get('to')) if b.get('to') not in (None, '') else dur
        except (TypeError, ValueError):
            return self._json({'ok': False, 'error': '起止秒数不是数字'}, 400)
        a = max(0.0, min(a, max(0.0, dur - 0.1)))
        e = max(a + 0.1, min(e, dur))
        w = int(info.get('width') or 1920)
        h = int(info.get('height') or 1080)
        if int(info.get('rotation') or 0) in (90, 270):
            w, h = h, w
        court = (get_state(path) or {}).get('court')
        # ★ 没有球场标定就不许扫：第一步的「裁切区涂灰」和「脚点过滤」都靠 court，
        #   缺了它产出的框/骨架与离线实验口径完全不同，页面拿去算轨迹会整体偏掉。
        #   宁可让用户先标球场，也不要静默产出一份不可用的数据。
        if not court:
            return self._json({'ok': False,
                               'error': '这条视频还没有球场标定（先标球场再跑人形检测）'}, 400)
        try:
            import pose_stage
            import pose_scan
        except Exception as ex:
            return self._json({'ok': False, 'error': '人形检测模块加载失败：%s' % ex}, 500)
        job = pose_scan.PoseScanJob(path, [(a, e)], vid_size=(w, h),
                                    variants=pose_stage.VARIANTS, court=court,
                                    on_flush=_pose_flush)
        with POSE_JOB_LOCK:
            POSE_JOBS[key_of(path)] = job
        job.start()
        return self._json({'ok': True, 'start': round(a, 2), 'end': round(e, 2),
                           'size': [w, h], 'variants': list(job.variants),
                           'court': bool(court)})

    def api_pose_scan_status(self, q=None):
        path = self._q_path(q)
        if not path:
            return self._json({'exists': False, 'has_data': False})
        with POSE_JOB_LOCK:
            job = POSE_JOBS.get(key_of(path))
        f = pose_scan_file(path)
        has = bool(f and os.path.isfile(f))
        if not job:
            return self._json({'exists': False, 'has_data': has})
        s = job.status()
        s['has_data'] = has
        return self._json(s)

    def api_pose_scan_data(self, q=None):
        """这条视频的人形扫描结果（与 pose_exp_results.json 同形，页面直接吃）。"""
        path = self._q_path(q)
        j = load_pose_scan(path) if path else None
        if not j:
            return self._json({'ok': False,
                               'error': '还没有人形检测数据（机标菜单 → 人形检测）'})
        j['ok'] = True
        return self._json(j)

    def api_pose_scan_clear(self, b):
        """清除这条视频的人形扫描结果（只删 posescan 文件；轨迹 / 人标不动）。"""
        path = self._b_path(b)
        if not path:
            return self._json({'ok': False, 'error': '没有打开视频'}, 400)
        with POSE_JOB_LOCK:
            job = POSE_JOBS.pop(key_of(path), None)
        if job and not job.done:
            # 先摘掉落盘回调再杀：否则作业收尾时会把刚删掉的文件又写回来
            job.on_flush = None
            job.kill()
        return self._json({'ok': True, 'removed': clear_pose_scan(path)})

    def api_pose_tracks_dump(self, b):
        """把前端算出的「追踪号 + 轨迹」原样落盘（调试用）。

        body: {variant, fps, rows:[{t, dets:[{id, ix, iy, viol, bbox, kpts, score}]}],
               foot:[[t, maxStep, nViol]]}
        只写 sig/pose_tracks_<变体>.json，不碰 app_state / 人标。
        """
        variant = (b or {}).get('variant') or ''
        f = pose_tracks_file(variant, self._b_path(b))
        if not f:
            return self._json({'ok': False, 'error': '变体名不合法或没有项目'})
        rows = (b or {}).get('rows') or []
        if not isinstance(rows, list) or not rows:
            return self._json({'ok': False, 'error': '没有轨迹数据'})
        foot = (b or {}).get('foot') or []
        ids = set()
        n_det = 0
        for row in rows:
            for e in (row.get('dets') or []):
                n_det += 1
                try:
                    ids.add(int(e.get('id')))
                except (TypeError, ValueError):
                    pass
        j = {'schema': 1, 'variant': variant, 'path': self._b_path(b),
             'fps': (b or {}).get('fps'),
             'n_frames': len(rows), 'n_det': n_det, 'n_ids': len(ids),
             'rows': rows, 'foot': foot,
             'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
        try:
            d = os.path.dirname(f)
            if d:
                os.makedirs(d, exist_ok=True)
            # ★ 临时文件名必须唯一：固定用 f + '.tmp' 时，两个并发 dump
            #   （两个变体同时算完 / 另一会话的隔离服务指向同一个目录）
            #   会各自 open 同一个 tmp 交替写，内容交错 → 落盘 JSON 解析失败。
            #   2026-12-07 实测两个变体的落盘文件都坏了（出现 `0.` 这种半截数字、
            #   关键点数组元素个数不对），就是这个原因。
            tmp = '%s.%d.%s.tmp' % (f, os.getpid(),
                                    time.strftime('%H%M%S') + str(id(j) % 100000))
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(j, fh, ensure_ascii=False)
            os.replace(tmp, f)
        except Exception as e:
            return self._json({'ok': False, 'error': '写入失败：%s' % e})
        return self._json({'ok': True, 'file': f, 'n_frames': len(rows),
                           'n_det': n_det, 'n_ids': len(ids)})

    def api_identity_labels_save(self, b):
        """保存身份标注（人工认人）：哪几段追踪号其实是同一个人。

        body: {variant, data:{schema, fps, h, step, names, assign:{id:[{f0,f1,who}]}}}
        who = -1 表示还没分配，0..6 表示人物轨道序号。
        只写 labels/identity_labels_<变体>.json，**不碰 app_state / 人标**。
        """
        b = b or {}
        # 人标活文件就落在项目文件夹的 cache/ 里 —— 只读项目一个字节都不能写；
        # 没打开项目也没有落点（用户口径：工作必须从项目开始）。
        with PROJ_LOCK:
            _pp, _ro = PROJECT['path'], bool(PROJECT['readonly'])
        if not _pp:
            return self._json({'ok': False, 'error': '还没有打开项目：人标要写进项目文件夹'}, 409)
        if _ro:
            return self._json({'ok': False,
                'error': '这是只读项目：不能写，改动不会保存（项目文件带只读属性）'}, 403)
        f = identity_labels_file(b.get('variant') or '')
        if not f:
            return self._json({'ok': False, 'error': '变体名不合法'})
        data = b.get('data')
        if not isinstance(data, dict) or not isinstance(data.get('assign'), dict):
            return self._json({'ok': False, 'error': '没有标注数据'})
        # ★ 号集合必须属于当前这一版轨迹，否则拒存。
        #   2026-12-09 17:31 的事故：一个还开着旧代码的标签页把上一版 45 个号的人标
        #   写回磁盘，而新轨迹只有 30 个号 —— 再打开页面就像「标注全丢了」。
        known = pose_track_ids(b.get('variant') or '')
        if known:
            bad = []
            for k in data['assign']:
                try:
                    if int(k) not in known:
                        bad.append(str(k))
                except (TypeError, ValueError):
                    bad.append(str(k))
            if bad:
                return self._json({
                    'ok': False,
                    'error': ('人标里有 %d 个号不属于当前这一版轨迹（现有 %d 个号）：%s%s。'
                              '页面拿的是旧编号，刷新页面（Ctrl+F5）再标。'
                              % (len(bad), len(known), '、'.join(bad[:5]),
                                 ' 等' if len(bad) > 5 else '')),
                    'n_known': len(known), 'n_bad': len(bad)})
        stamp = time.strftime('%Y-%m-%d %H:%M:%S')
        j = {'schema': 1, 'variant': b.get('variant'), 'saved': stamp, 'data': data}
        try:
            d = os.path.dirname(f)
            if d:
                os.makedirs(d, exist_ok=True)
            # 临时名必须唯一（两个标签页 / 隔离服务指向同一个目录会互相踩）
            tmp = '%s.%d.%s.tmp' % (f, os.getpid(),
                                    time.strftime('%H%M%S') + str(id(j) % 100000))
            with open(tmp, 'w', encoding='utf-8') as fh:
                json.dump(j, fh, ensure_ascii=False)
            os.replace(tmp, f)
            back = json.load(open(f, encoding='utf-8'))   # 回读断言：只看 ok 不算数
            if len((back.get('data') or {}).get('assign') or {}) != len(data['assign']):
                return self._json({'ok': False, 'error': '回读不一致'})
        except Exception as e:
            return self._json({'ok': False, 'error': '写入失败：%s' % e})
        # 项目文件里的 idlabel 是给「换机器 / 只有项目文件」时用的快照，趁热更新一次；
        # 写不进去不算失败（正本在项目 cache/ 里），只记日志。
        try:
            okp, _dp, errp = project_write(force=True)
            if not okp and errp:
                glog('[人标] 项目文件没更新：%s' % errp)
        except Exception:
            pass
        return self._json({'ok': True, 'file': f, 'saved': stamp,
                           'n_tracks': len(data['assign'])})

    def api_identity_labels_get(self, q):
        """读回身份标注；文件不存在就返回 error='not found'（页面据此判断磁盘存盘是否可用）。"""
        variant = (q.get('variant') or [''])[0] if q else ''
        f = identity_labels_file(variant)
        if not f:
            return self._json({'ok': False, 'error': '变体名不合法'})
        if not os.path.isfile(f):
            return self._json({'ok': False, 'error': 'not found'})
        try:
            j = json.load(open(f, encoding='utf-8'))
        except Exception as e:
            return self._json({'ok': False, 'error': '读取失败：%s' % e})
        return self._json({'ok': True, 'saved': j.get('saved'), 'data': j.get('data')})

    def api_idlabel_status(self, q):
        """缩略图索引 vs 当前轨迹落盘：是不是同一版。

        2026-12-09 的事故：另一个会话重跑了 640+256，pose_tracks_<变体>.json 被覆盖
        （45 号 / 18642 框 → 40 号 / 18606 框），而 sig/idlabel_<变体>/ 里的索引和
        18642 张图还是旧的。轨道画的是旧 #6，画面叠加是新编号 —— 点过去「里面没有 #6」。
        这里只比文件元数据（大小 + mtime），O(1)，不解析 10 MB 的 json。
        """
        variant = (q.get('variant') or [''])[0] if q else ''
        src = pose_tracks_file(variant)
        if not src:
            return self._json({'ok': False, 'error': '变体名不合法或没有项目'})
        d = _locate('idlabel_thumbs', None, variant=variant)
        idx = os.path.join(d, 'index.json') if d else ''
        if not os.path.isfile(src):
            return self._json({'ok': False, 'error': '轨迹落盘文件不存在'})
        if not os.path.isfile(idx):
            return self._json({'ok': False, 'error': '还没有缩略图索引'})
        try:
            with open(idx, encoding='utf-8') as f:
                ix = json.load(f)
        except Exception as e:
            return self._json({'ok': False, 'error': '索引读不了：%s' % e})
        st = os.stat(src)
        now = dict(bytes=int(st.st_size), mtime=int(st.st_mtime),
                   n_det=ix.get('src_n_det'), n_ids=ix.get('src_n_ids'))
        # 大小一样就认为同一版；mtime 只作参考（拷贝/触碰过会变，不该误报）
        same = (int(ix.get('src_bytes') or -1) == now['bytes'])
        if same:
            return self._json({'ok': True, 'same': True, 'now': now,
                               'generated': ix.get('generated')})
        # 字节数不同不代表内容不同：页面重算后用 python json 落盘的写法（逗号后带空格）
        # 和离线脚本（JS 紧凑写法）字节数能差 40 万，但号一模一样。
        # 2026-12-09 就因为这个误报「编号全变了，别标」，逼人白跑一次缩略图重建。
        # 这里再比一次「号 → 帧集合」的指纹，内容相同就算同一版。
        try:
            with open(src, encoding='utf-8') as f:
                tr = json.load(f)
            by_id = {}
            n_det = 0
            for r in (tr.get('rows') or []):
                f0 = int(round(float(r.get('t') or 0) * 30))
                for d in (r.get('dets') or []):
                    n_det += 1
                    by_id.setdefault(int(d.get('id')), []).append(f0)
            now['n_det'] = int(tr.get('n_det') or n_det)
            now['n_ids'] = int(tr.get('n_ids') or len(by_id))
            now['fps'] = tr.get('fps')
            a = _id_sig(by_id)
            b = _id_sig({int(k): v for k, v in (ix.get('tracks') or {}).items()})
            if a and a == b:
                return self._json({'ok': True, 'same': True, 'now': now,
                                   'generated': ix.get('generated'),
                                   'note': '字节数不同，但号与帧的对应关系完全一致'})
        except Exception:
            pass
        return self._json({'ok': True, 'same': False, 'now': now,
                           'was': dict(bytes=ix.get('src_bytes'),
                                       n_det=ix.get('src_n_det'),
                                       n_ids=ix.get('src_n_ids'),
                                       generated=ix.get('generated')),
                           'hint': '重跑 venv\\Scripts\\python.exe _t_idlabel_prep.py --force'})

    def api_spec(self, q=None):
        """时间轴「频谱图」轨道：整段频谱大图 + 尺寸元信息。"""
        path = self._q_path(q)
        if not path:
            return self._json({'ok': False, 'error': '没有打开视频'})
        mf = spec_meta(path)
        pf = spec_png(path)
        if not (os.path.isfile(mf) and os.path.isfile(pf)):
            return self._json({'ok': False,
                               'hint': '还没有频谱图：运行 venv\\Scripts\\python.exe '
                                       '<生成脚本> "%s"' % path})
        try:
            with open(mf, encoding='utf-8') as f:
                m = json.load(f)
        except Exception:
            return self._json({'ok': False})
        m['ok'] = True
        m['url'] = '/sig/' + os.path.basename(pf)
        return self._json(m)

    def api_state(self, q=None):
        path = self._q_path(q)
        if not path:
            return self._json(dict(open=False, last=STATE.get('__last__')))
        st = get_state(path)
        gi = gap_info(path)
        # 机标回合的「最终版」在后台算（击球声链 + 发球画 + 死球画）。
        # 老状态文件里没有 auto_final 时，这里按当前数据补算一次。
        final = ensure_auto_final(st, path)
        with STATE_LOCK:
            tracks = normalize_tracks(st, path)
            # 每条轨道都要带播放 token（前端要用 <video src="/video?token=...">）
            for _t in tracks:
                _t['token'] = token_for(_t['path'])
            out = dict(open=True, path=path, name=os.path.basename(path),
                       time=st.get('time', 0), viewStart=st.get('viewStart', 0),
                       viewSpan=st.get('viewSpan', 0), manual=st['manual'],
                       auto=st['auto'], auto_final=final,
                       detectedUntil=st.get('detectedUntil', 0),
                       hits=st['hits'], neg_hits=st['neg_hits'], auto_hits=st['auto_hits'],
                       landings=st['landings'],
                       auto_lands=st.get('auto_lands') or [],
                       shoe_cont=st.get('shoe_cont') or [],
                       shoe_burst=st.get('shoe_burst') or [],
                       footstep=st.get('footstep') or [],
                       auto_shoe_cont=st.get('auto_shoe_cont') or [],
                       auto_shoe_burst=st.get('auto_shoe_burst') or [],
                       auto_footstep=st.get('auto_footstep') or [],
                       vhit_manual=st.get('vhit_manual') or [],
                       hits_audible=st.get('hits_audible') or [],
                       man_events=st.get('man_events') or [],
                       coverage=st.get('coverage') or [],
                       coverage_motion=st.get('coverage_motion') or [],
                       coverage_seg=st.get('coverage_seg') or [],
                       court=st.get('court') or None,
                       tracks=tracks,
                       gaps=gi['gaps'], covered=gi['covered'])
        return self._json(out)

    def api_save_state(self, b):
        path = self._b_path(b)
        if not path:
            return self._json({'ok': False})
        # 归属别的项目 / 只读项目要写标注：当场说清楚（不往 app_state 兜底，见 §46）
        _ow = _owned_elsewhere(path)
        if _ow and any(k in b for k in _ANNOT_KEYS):
            return self._json({'ok': False,
                'error': '这个视频属于项目「%s」，请先打开那个项目再改（标注只存在项目文件里）'
                         % recent_stem(_ow)}, 409)
        _ro = _readonly_blocks(path, b)
        if _ro:
            return self._json({'ok': False, 'error': _ro}, 403)
        st = get_state(path)
        if 'manual' in b and manual_drop_blocked(st['manual'], b['manual'], b.get('force')):
            return self._json({
                'error': '人标回合从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['manual']), len(b['manual'])),
                'manual': len(st['manual']), 'incoming': len(b['manual'])
            }, 409)
        if 'hits' in b and hits_drop_blocked(st['hits'], b['hits'], b.get('force')):
            return self._json({
                'error': '人标击球从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['hits']), len(b['hits'])),
                'hits': len(st['hits']), 'incoming': len(b['hits'])
            }, 409)
        with STATE_LOCK:
            if 'time' in b:
                # 前端报的就是时间轴时间（phNow()），原样存
                st['time'] = round(float(b['time']), 2)
            if 'viewStart' in b:
                st['viewStart'] = round(float(b['viewStart']), 2)
            if 'viewSpan' in b:
                st['viewSpan'] = round(float(b['viewSpan']), 2)
            if 'court' in b:
                st['court'] = normalize_court(b['court'])
            if 'tracks' in b and isinstance(b['tracks'], list):
                # 前端整体提交轨道表（offset / 勾选 / 静音 / 场地标定 / 时长）。
                # 只在这里校验结构，具体规范化交给 normalize_tracks。
                st['tracks'] = b['tracks'][:MAX_TRACKS]
                normalize_tracks(st, path)
            if 'manual' in b:
                st['manual'] = b['manual']
            if 'hits' in b:
                st['hits'] = sorted(round(float(x), 2) for x in b['hits'])
            if 'neg_hits' in b:
                st['neg_hits'] = sorted(round(float(x), 2) for x in b['neg_hits'])
            if 'landings' in b:
                st['landings'] = sorted(round(float(x), 2) for x in b['landings'])
            if 'hits_audible' in b:
                st['hits_audible'] = sorted(round(float(x), 2) for x in b['hits_audible'])
            if 'man_events' in b:
                st['man_events'] = [
                    {'t': round(float(e['t']), 2), 'type': str(e['type'])}
                    for e in b['man_events']
                    if isinstance(e, dict) and 't' in e and 'type' in e]
            for _k in ('shoe_cont', 'shoe_burst', 'footstep'):
                if _k in b:
                    new = sorted(round(float(x), 2) for x in b[_k])
                    old = st.get(_k) or []
                    # 旧页面手里是空列表，一次保存就会把已有标注清空 —— 拒绝骤降
                    if len(old) >= 2 and len(new) < max(1, len(old) // 2):
                        continue
                    st[_k] = new
            # auto / detectedUntil 由检测作业维护，不接受前端回写，
            # 否则多个标签页会把旧结果覆盖回来
            if 'ui' in b and isinstance(b['ui'], dict):
                # 界面开关 / 速度 / 音量 / 当前列表 / 当前条目：整份存下来，
                # 打开项目时原样还原（历史版本没有这个字段也不影响）
                st['ui'] = b['ui']
            st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        save_state()
        if 'ui' in b and isinstance(b['ui'], dict):
            k = os.path.normcase(os.path.abspath(path))
            with PROJ_LOCK:
                if PROJECT['main'] and os.path.normcase(os.path.abspath(PROJECT['main'])) == k:
                    PROJECT['ui'] = b['ui']
        if project_owns(path):
            # 带 ui 的请求（用户刚动过开关）立刻落盘；只有播放头的请求按 1 s 节流
            ok, _dest, werr = project_write(force=('ui' in b))
            # ★ 写不进去就当场说，不再往 app_state 兜底（用户口径）。播放头 / 开关这类
            #   会话信息写失败不值得每 3 秒弹一次，所以只在「真写标注」时报错。
            if not ok and any(k in b for k in _ANNOT_KEYS):
                return self._json({'ok': False, 'error':
                    '改动只存在内存里，没能写进项目文件：%s' % werr}, 409)
        return self._json({'ok': True})

    def api_detect_start(self, b):
        """开始机标。

        2026-11-29 起按「缺口」起作业：先算当前视频还缺哪几段，
        挑播放头所在的那个缺口，从播放头这一侧开始扫。
        """
        path = self._b_path(b)
        if not path:
            return self._json({'error': '没有打开视频'}, 400)
        old = job_of(path)
        if old and not old._finished:
            if not kill_job(old):
                return self._json({'error': '旧检测作业没有正常退出，稍后再试'}, 409)
        sup = sup_of(path)
        play = play_of(path)
        sup['stopped'] = False        # 用户主动开始 → 解除之前「终止」留下的禁令
        _LAST_USER_ACTION[key_of(path)] = time.time()   # 告诉监督线程「别插队」
        info = probe(path)
        dur = float(info['duration'] or 0)
        try:
            start = float(b.get('from') or 0)
        except (TypeError, ValueError):
            start = 0.0
        start = max(0.0, min(start, max(0.0, dur - 1.0)))
        if dur - start < 1.0:
            return self._json({'error': '当前位置已接近片尾'}, 400)
        play['t'] = start
        sup['manual'] = True          # 手动模式：即使没在播放也把缺口补完
        st = get_state(path)
        gs = gapfill.gaps(effective_coverage(st), dur)
        target = gapfill.pick_target(gs, start, GAP_WINDOW)
        if not target:
            target = (0.0, dur)
        job = start_gap_job(path, dur, target, start, foreground=True)
        if not job:
            return self._json({'error': '无法生成扫描区间'}, 400)
        return self._json({'ok': True, 'start': job.t0, 'end': job.t1,
                           'gen': gen_of(path), 'gap': [target[0], target[1]],
                           'segs': [list(s) for s in job.passes]})

    def api_detect_playhead(self, b):
        """前端上报播放位置和播放状态。

        缺口调度靠它盯住「当前播放位置后面 0~30s」有没有机标数据缺口。
        这里只记录位置，真正的「切作业」由监督线程去做（避免 HTTP 请求被换作业卡住）。

        resume=1 表示「用户重新开始播了」→ 解除之前点「终止」留下的禁令，
        缺口调度可以继续自动补扫。
        """
        path = self._b_path(b)
        if not path:
            return self._json({'ok': False})
        try:
            t = float(b.get('t') or 0.0)
        except (TypeError, ValueError):
            t = 0.0
        play = play_of(path)
        play['t'] = max(0.0, t)
        play['playing'] = bool(b.get('playing'))
        play['at'] = time.time()
        if b.get('resume'):
            sup_of(path)['stopped'] = False
        SUP_WAKE.set()
        gi = gap_info(path)
        return self._json({'ok': True, 't': play['t'], 'playing': play['playing'],
                           'gaps': gi['gaps'], 'covered': gi['covered']})

    def api_detect_retarget(self, b):
        """老前端调用的「改播放位置」接口。

        2026-11-29 起语义变了：**不再**一改位置就把机标整体切过去，
        只把新位置报给服务端，由缺口调度按「播放头后面 0~30s 有没有缺口」来决定。
        """
        path = self._b_path(b)
        if not path:
            return self._json({'ok': False})
        try:
            t = float(b.get('t'))
        except (TypeError, ValueError):
            t = 0.0
        play = play_of(path)
        play['t'] = max(0.0, t)
        play['playing'] = True
        play['at'] = time.time()
        SUP_WAKE.set()
        return self._json({'ok': True, 'running': bool(job_of(path) and not job_of(path)._finished),
                           'gen': gen_of(path)})

    def api_detect_status(self, q):
        path = self._q_path(q)
        if not path:
            return self._json(dict(running=False, exists=False, auto=[], auto_hits=[],
                                   hits=[], motion=[], n_hit=0, n_mot=0,
                                   progress=0, processed=0, gen=0,
                                   gaps=[], covered=0.0, duration=0.0,
                                   job_path='', stopped=False, foreground=False,
                                   gapfill=False))
        play = play_of(path)
        # 前端顺手把播放头报上来：缺口调度要盯住「播放头后面 0~30s」
        try:
            ph = (q.get('ph') or [None])[0]
            if ph is not None:
                play['t'] = max(0.0, float(ph))
                # 轮询本身就是「这个标签页还活着」的心跳；播放/暂停状态仍以
                # /api/detect/playhead 上报的为准。
                play['at'] = time.time()
        except (TypeError, ValueError):
            pass
        gi = gap_info(path)
        sup = sup_of(path)
        job = job_of(path)
        stopped = bool(sup.get('stopped'))
        playing = play_active(path)
        if not job:
            return self._json(dict(running=False, exists=False, auto=[],
                                   hits=[], motion=[], n_hit=0, n_mot=0,
                                   progress=0, processed=0, gen=gen_of(path),
                                   gaps=gi['gaps'], covered=gi['covered'],
                                   duration=gi['duration'], job_path='', stopped=stopped,
                                   # 没有作业时也要有这个字段：前端靠它判断
                                   # 「这个作业该不该带着画面走」，缺字段会让前端
                                   # 拿到 undefined（虽然 falsy，但两个分支不一致）。
                                   foreground=False,
                                   gapfill=bool(gi['gaps']) and not stopped and playing))
        a = int((q.get('after_seg') or ['0'])[0])
        h = int((q.get('after_hit') or ['0'])[0])
        m = int((q.get('after_mot') or ['0'])[0])
        out = job.status(a, h, m)
        out['exists'] = True
        out['gen'] = gen_of(path)
        out['retarget'] = bool(getattr(job, 'retargeting', False))
        out['job_path'] = os.path.abspath(getattr(job, 'path', '') or '')
        out['foreground'] = bool(getattr(job, 'foreground', False))
        out['stopped'] = stopped
        out['gaps'] = gi['gaps']
        out['covered'] = gi['covered']
        out['duration'] = gi['duration']
        out['gapfill'] = (bool(gi['gaps']) and not stopped and
                          (playing or bool(out.get('running'))))
        with STATE_LOCK:
            st = get_state(path)
            out['auto'] = [dict(g) for g in st['auto']]
            out['auto_hits'] = [list(x) for x in st['auto_hits']]
            out['auto_lands'] = [float(x) for x in (st.get('auto_lands') or [])]
        return self._json(out)

    def api_detect_pause(self, b):
        path = self._b_path(b)
        if not path:
            return self._json({'ok': False})
        job = job_of(path)
        if not job:
            return self._json({'ok': False})
        job.pause = bool(b.get('paused'))
        return self._json({'ok': True, 'paused': job.pause})

    def api_detect_stop(self, b=None):
        path = self._b_path(b or {})
        if not path:
            return self._json({'ok': True})
        sup = sup_of(path)
        sup['manual'] = False
        sup['stopped'] = True     # 别让缺口调度 0.5s 后又把它起回来
        job = job_of(path)
        if job:
            job.kill()
            job.pause = False
        return self._json({'ok': True})

    def api_clear_auto(self, b=None):
        """清除当前视频的机标结果（机标回合 + 机标击球 + 扫描进度），保留人标。"""
        path = self._b_path(b or {})
        if not path:
            return self._json({'error': '没有打开视频'}, 400)
        # 「清除」也是写标注：归属别的项目 / 只读项目时当场说清楚（不往 app_state 兜底）
        _ow = _owned_elsewhere(path)
        if _ow:
            return self._json({'ok': False,
                'error': '这个视频属于项目「%s」，请先打开那个项目再改'
                         % recent_stem(_ow)}, 409)
        with PROJ_LOCK:
            _ro = bool(PROJECT['readonly'])
        if _ro and project_owns(path):
            return self._json({'ok': False,
                'error': '这是只读项目：不能写，改动不会保存（项目文件带只读属性）'}, 403)
        # 检测线程退出时会做一次 final publish；等它写完再清，避免刚清完又被写回
        job = job_of(path)
        if job and not job._finished:
            job.kill()
            job.pause = False
            for _ in range(100):
                if job._finished:
                    break
                time.sleep(0.05)
        st = get_state(path)
        backup_state_file(force=True)
        # 时间轴上画出来的机标轨道，数据不一定在 app_state.json 里：
        #   「击球画」= 扫描实时写入的 sig/vhit_<key>.json
        #   「声音频谱」= 扫描实时渲染的 sig/spec_<key>.png/.json + 原始列 .npz
        # 「清除」要把它们一起挪走，否则界面说清了、轨道还在。
        # 都是改名成 .bak（可恢复）。
        vbak = clear_cache_file(vhit_file(path))
        gbak = clear_cache_file(ground_file(path))
        sbak = clear_cache_file(signal_track_file(path))
        spbak = clear_cache_file(spec_png(path))
        spmbak = clear_cache_file(spec_meta(path))
        spcbak = clear_cache_file(spec_cols_file(path))
        with SPEC_LOCK:
            SPEC_MEM.pop(key_of(path), None)
        with STATE_LOCK:
            st['auto'] = []
            st['auto_final'] = []
            st.pop('auto_final_stamp', None)
            st['auto_hits'] = []
            st['auto_lands'] = []
            st['auto_shoe_cont'] = []
            st['auto_shoe_burst'] = []
            st['auto_footstep'] = []
            st['detectedUntil'] = 0.0
            st['coverage'] = []        # 声音击球账本
            st['coverage_motion'] = []  # 画面运动量账本
            st['coverage_seg'] = []     # 回合段账本
            st['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
        # 机标结果是项目数据：只落 app_state 的话，归属项目的视频那份会被剥掉（§46）
        flush_state(path)
        return self._json({'ok': True, 'path': path,
                           'vhit_backup': vbak, 'ground_backup': gbak,
                           'signal_backup': sbak,
                           'spec_backup': spbak, 'spec_meta_backup': spmbak,
                           'spec_cols_backup': spcbak})

    def api_manual(self, b):
        path = self._b_path(b)
        if not path:
            return self._json({'error': 'no video'}, 400)
        # 归属别的项目 / 只读项目：标注写不进去，当场说清楚（不往 app_state 兜底，见 §46）
        _ow = _owned_elsewhere(path)
        if _ow:
            return self._json({'ok': False,
                'error': '这个视频属于项目「%s」，请先打开那个项目再改（标注只存在项目文件里）'
                         % recent_stem(_ow)}, 409)
        _ro = _readonly_blocks(path, b)
        if _ro:
            return self._json({'ok': False, 'error': _ro}, 403)
        st = get_state(path)
        # 「豁免骤降保护」按类别给：清空球落只豁免球落，不会连带把别的类别写回去。
        # 老前端只发 force=true（整体豁免），保持兼容。
        fk = b.get('force_keys')
        if fk is None:
            fk = ['manual', 'hits', 'neg_hits', 'landings'] if b.get('force') else []

        def forced(key):
            return key in fk

        if 'manual' in b and not forced('manual') and \
                manual_drop_blocked(st['manual'], b['manual'], False):
            return self._json({
                'error': '人标回合从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['manual']), len(b['manual'])),
                'manual': len(st['manual']), 'incoming': len(b['manual'])
            }, 409)
        if 'hits' in b and not forced('hits') and \
                hits_drop_blocked(st['hits'], b['hits'], False):
            return self._json({
                'error': '人标击球从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['hits']), len(b['hits'])),
                'hits': len(st['hits']), 'incoming': len(b['hits'])
            }, 409)
        if 'landings' in b and not forced('landings') and \
                landings_drop_blocked(st['landings'], b['landings'], False):
            return self._json({
                'error': '人标球落从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st['landings']), len(b['landings'])),
                'landings': len(st['landings']), 'incoming': len(b['landings'])
            }, 409)
        if 'hits_audible' in b and not forced('hits_audible') and \
                audible_drop_blocked(st.get('hits_audible'), b['hits_audible'], False):
            return self._json({
                'error': '人标可闻击球从 %d 个骤降到 %d 个，已拒绝写入以防误覆盖' % (
                    len(st.get('hits_audible') or []), len(b['hits_audible'])),
                'hits_audible': len(st.get('hits_audible') or []),
                'incoming': len(b['hits_audible'])
            }, 409)
        with STATE_LOCK:
            st['manual'] = b.get('manual', st['manual'])
            if 'hits' in b:
                st['hits'] = sorted(round(float(x), 2) for x in b['hits'])
            if 'neg_hits' in b:
                st['neg_hits'] = sorted(round(float(x), 2) for x in b['neg_hits'])
            if 'landings' in b:
                st['landings'] = sorted(round(float(x), 2) for x in b['landings'])
            if 'hits_audible' in b:
                st['hits_audible'] = sorted(round(float(x), 2) for x in b['hits_audible'])
            if 'man_events' in b:
                st['man_events'] = [
                    {'t': round(float(e['t']), 2), 'type': str(e['type'])}
                    for e in b['man_events']
                    if isinstance(e, dict) and 't' in e and 'type' in e]
            for _k in ('shoe_cont', 'shoe_burst', 'footstep'):
                if _k in b:
                    new = sorted(round(float(x), 2) for x in b[_k])
                    old = st.get(_k) or []
                    # 旧页面手里是空列表，一次保存就会把已有标注清空 —— 拒绝骤降
                    if not forced(_k) and len(old) >= 2 and len(new) < max(1, len(old) // 2):
                        continue
                    st[_k] = new
            if 'vhit_manual' in b:
                st['vhit_manual'] = sorted(round(float(x), 2) for x in b['vhit_manual'])
        save_state()
        _ok, _dest, werr = project_write() if project_owns(path) else (True, '', '')
        out = {'ok': bool(_ok), 'count': len(st['manual']), 'hits': len(st['hits']),
               'neg_hits': len(st['neg_hits']), 'landings': len(st['landings']),
               'hits_audible': len(st.get('hits_audible') or [])}
        if not _ok:
            # 用户口径：写不进项目文件就直接提示，不悄悄转存 app_state
            out['error'] = '改动只存在内存里，没能写进项目文件：%s' % werr
        return self._json(out, 200 if _ok else 409)

    def api_export_manual(self, q=None):
        path = self._q_path(q)
        if not path:
            return self._json({'error': 'no video'}, 400)
        st = get_state(path)
        root = project_dir()
        if not root:
            return self._json({'error': '还没有打开项目：导出表只能写进项目文件夹'}, 409)
        outdir = os.path.join(root, 'manual_labels')
        os.makedirs(outdir, exist_ok=True)
        name = os.path.splitext(os.path.basename(path))[0]
        ts = time.strftime('%Y%m%d_%H%M%S')
        out = os.path.join(outdir, '%s_%s.csv' % (name, ts))
        dur = 0.0
        try:
            dur = probe(path)['duration']
        except Exception:
            pass
        lines = ['idx,start_s,end_s,duration_s,video_name,video_path,video_duration_s,exported_at']
        with STATE_LOCK:
            rows = list(st['manual'])
        for i, (a, e2) in enumerate(rows, 1):
            lines.append('%d,%.2f,%.2f,%.2f,%s,%s,%.2f,%s' % (
                i, a, e2, e2 - a, name, path.replace(',', ' '), dur,
                time.strftime('%Y-%m-%d %H:%M:%S')))
        data = '\ufeff' + '\r\n'.join(lines) + '\r\n'
        with open(out, 'w', encoding='utf-8') as f:
            f.write(data)
        body = data.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'text/csv; charset=utf-8')
        self.send_header('Content-Disposition',
                         'attachment; filename="%s_manual.csv"' % quote(name))
        self.send_header('X-Saved-Path', quote(out))
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def api_proxy_build(self, b=None):
        path = self._b_path(b or {})
        if not path:
            return self._json({'error': 'no video'}, 400)
        px = proxy_of(path)
        if not px['running']:
            build_proxy(path)
        return self._json({'ok': True})

    def api_clip(self, b):
        path = self._b_path(b)
        if not path:
            return self._json({'error': 'no video'}, 400)
        a = float(b.get('start', 0))
        e2 = float(b.get('end', 0))
        a = max(0.0, a - LEAD_IN)      # 导出往前多带一秒（不改回合数据）
        # 前端传的是时间轴时间；ffmpeg 要按视频本地时间 seek
        off = tl_off(path)
        a, e2 = max(0.0, a - off), max(0.0, e2 - off)
        if e2 - a < 0.3:
            return self._json({'error': '区间太短'}, 400)
        try:
            out, outdir = encode_clip(path, a, e2)
        except Exception as e:
            return self._json({'error': str(e)[:200]}, 500)
        return self._json({'ok': True, 'path': out, 'dir': outdir})

    def api_clip_start(self, b):
        """异步导出片段：先返回，前端轮询 /api/clip/status 拿进度"""
        path = self._b_path(b)
        if not path:
            return self._json({'error': 'no video'}, 400)
        multi = isinstance(b.get('tracks'), list) and len(b['tracks']) > 1
        a = float(b.get('start', 0))
        e2 = float(b.get('end', 0))
        a = max(0.0, a - LEAD_IN)      # 导出往前多带一秒（不改回合数据）
        if e2 - a < 0.3:
            return self._json({'error': '区间太短'}, 400)
        if multi:
            spec = dict(b)
            spec['main'] = path
            spec['start'] = a
            spec['end'] = e2
            n = len(b['tracks'])
            ow, oh = multi_canvas(b.get('layout') or {})
            try:
                outdir, out = clip_path_multi(path, a, e2, n, '%dx%d' % (ow, oh))
            except Exception as e:
                return self._json({'ok': False, 'error': '导出目录不可写：%s' % str(e)[:160]}, 500)
            clip = clip_of(path)
            srcs = [t.get('path') for t in b['tracks'] if t.get('path')]
            newest = max([os.path.getmtime(p) for p in srcs if os.path.isfile(p)] or [0])
            if os.path.isfile(out) and os.path.getmtime(out) >= newest \
                    and os.path.getsize(out) > 20000:
                with CLIP_LOCK:
                    clip.update(running=False, progress=1.0, path=out, error=None,
                                name=os.path.basename(out), key=None, cached=True)
                return self._json({'ok': True, 'cached': True, 'path': out,
                                   'name': clip['name']})
            if clip['running']:
                return self._json({'error': '已有片段在导出，请稍候'}, 409)

            def work_multi():
                try:
                    encode_clip_multi(spec)
                except Exception as e:
                    with CLIP_LOCK:
                        clip.update(running=False, error=str(e)[:200], path=None)

            threading.Thread(target=work_multi, daemon=True).start()
            return self._json({'ok': True, 'cached': False,
                               'name': os.path.basename(out)})
        # 单轨：ffmpeg 按视频本地时间 seek
        off = tl_off(path)
        a, e2 = max(0.0, a - off), max(0.0, e2 - off)
        if e2 - a < 0.3:
            return self._json({'error': '区间太短'}, 400)
        try:
            outdir, out = clip_path_of(path, a, e2)
        except Exception as e:
            # 目录不可写等情况必须明确返回，否则连接被关闭、前端只看到「没有导出成功的文件」
            return self._json({'ok': False, 'error': '导出目录不可写：%s' % str(e)[:160]}, 500)
        # 已导出且比源文件新：直接复用，秒出
        clip = clip_of(path)
        if os.path.isfile(out) and os.path.getmtime(out) >= os.path.getmtime(path) \
                and os.path.getsize(out) > 20000:
            with CLIP_LOCK:
                clip.update(running=False, progress=1.0, path=out, error=None,
                            name=os.path.basename(out), key=None, cached=True)
            return self._json({'ok': True, 'cached': True, 'path': out, 'name': clip['name']})
        if clip['running']:
            return self._json({'error': '已有片段在导出，请稍候'}, 409)
        with CLIP_LOCK:
            clip.update(running=True, progress=0.0, path=None, error=None,
                        name=os.path.basename(out), cached=False)

        def work():
            try:
                encode_clip(path, a, e2)
                with CLIP_LOCK:
                    clip.update(running=False, progress=1.0, error=None)
            except Exception as e:
                with CLIP_LOCK:
                    clip.update(running=False, error=str(e)[:200], path=None)

        threading.Thread(target=work, daemon=True).start()
        return self._json({'ok': True, 'cached': False, 'name': os.path.basename(out)})

    def api_clipboard(self, b):
        """把文件放入 Windows 剪贴板（文件列表），可直接粘贴到微信等应用"""
        path = b.get('path') or ''
        paths = b.get('paths')
        if isinstance(paths, list) and paths:
            files = paths
        else:
            files = [path] if path else []
        if not files or not all(p and os.path.isfile(p) for p in files):
            return self._json({'error': '文件不存在'}, 400)
        ok, err = copy_file_to_clipboard(files)
        if ok:
            return self._json({'ok': True})
        return self._json({'error': err}, 500)

    def api_reveal(self, b):
        path = b.get('path') or ''
        try:
            if path and os.path.exists(path):
                subprocess.Popen(['explorer', '/select,', os.path.normpath(path)])
            elif b.get('dir'):
                subprocess.Popen(['explorer', os.path.normpath(b['dir'])])
        except Exception:
            pass
        return self._json({'ok': True})

    # ---- 多视频轨道 ----
    def api_track_pick(self):
        """「+」按钮：在服务器这台机器上弹文件框，返回路径 + 时长/分辨率。"""
        path, err = self.ask_video('选择第二个机位视频')
        if not path or not os.path.isfile(path):
            return self._json({'cancelled': True, 'error': err})
        path = os.path.abspath(path)
        try:
            info = probe(path)
        except Exception as e:
            return self._json({'cancelled': False, 'error': '读不了这个视频：%s' % str(e)[:160]})
        return self._json(dict(cancelled=False, path=path, name=os.path.basename(path),
                               token=token_for(path), video=info))

    def api_track_remove(self, b):
        """删掉一条视频轨道。删第一轨时，第二轨顺位继承成为新的主视频（用户 2026-12-08 要求）。

        为什么只有第一轨要走服务端：主视频是「这个项目的身份」——项目文件里的 main、
        app_state 的 key、sig/ 下的信号缓存、机标作业全都按它的路径走。换主视频等于换身份：
        人标要搬到新 identity 下，PROJECT / __last__ / 项目文件都要一起改。
        第二轨及之后删起来只是数组少一项，前端 saveTracks 就够，不必走这里。

        时间基：标注存的是**时间轴时间**，跟「谁当主视频」无关，所以人标一个字不用动，
        搬过去就直接落在原处（前提是两机位已经按声音对齐过，否则本来就错位）。
        场地标定：第二轨有几条就搬几条（2026-12-08 晚用户要求，不许只留第一条）；
        其中最早那条进 st['court'] 供机标使用，其余仍留在 tracks[].courts 里给裁剪/显示用。
        """
        old = self._b_path(b)
        try:
            i = int(b.get('i') if b.get('i') is not None else 0)
        except (TypeError, ValueError):
            i = 0
        if not old or not os.path.isfile(old):
            return self._json({'ok': False, 'error': '没有打开视频'}, 400)
        if i != 0:
            return self._json({'ok': False,
                               'error': '只有第一轨需要服务端处理；其余轨道前端自己删'}, 400)
        old = os.path.abspath(old)
        st_old = get_state(old)
        trs = [dict(t) for t in normalize_tracks(st_old, old)]
        if len(trs) < 2:
            return self._json({'ok': False, 'error': '只有一条视频轨道，删掉就没有画面了'}, 400)
        new_main = os.path.abspath(trs[1]['path'])
        if os.path.normcase(new_main) == os.path.normcase(old):
            return self._json({'ok': False, 'error': '第二轨和第一轨是同一个文件'}, 400)
        if not os.path.isfile(new_main):
            return self._json({'ok': False,
                               'error': '第二轨的视频文件找不到了：%s' % trs[1]['path']}, 400)
        # 原主视频的机标作业先停（它扫的是那条片子，主视频换掉之后没人看它了）
        self._kill_job_of(old)
        try:
            off_gap = float(trs[1].get('offset') or 0.0) - float(trs[0].get('offset') or 0.0)
        except (TypeError, ValueError):
            off_gap = 0.0
        rest = trs[1:]
        st_new = get_state(new_main)
        with STATE_LOCK:
            for f in CARRY_ON_MAIN_SWITCH:
                if f in st_old:
                    v = st_old[f]
                    st_new[f] = list(v) if isinstance(v, list) else v
            st_new['tracks'] = rest
            st_new['_timebase'] = TIMEBASE
            st_new['ui'] = st_old.get('ui') or st_new.get('ui') or {}
            # 机标只认最早那条单应；rest[0]['courts'] 里其余几条原样留在轨道上
            st_new['court'] = ((rest[0].get('courts') or [{}])[0].get('court')
                               if (rest[0].get('courts') or []) else None)
            st_new['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
            # 原主视频从此只是「一条普通轨道」：轨道表收缩成它自己，
            # 不然它的状态里还留着别的机位，以后单独打开这部片子会冒领轨道
            st_old['tracks'] = [trs[0]]
        normalize_tracks(st_new, new_main)
        with PROJ_LOCK:
            is_proj = bool(PROJECT['main']) and \
                os.path.normcase(os.path.abspath(PROJECT['main'])) == os.path.normcase(old)
            if is_proj:
                PROJECT['main'] = new_main
        if is_proj:
            project_remember()
        save_state()
        out = self._open_video(new_main)
        if is_proj:
            project_write(force=True)     # 项目文件的 main 也要跟着改，否则刷新又回到旧主视频
        out['removed'] = trs[0].get('name') or os.path.basename(old)
        out['align_offset'] = round(off_gap, 3)
        return self._json(out)

    def api_track_reorder(self, b):
        """调整视频轨道的上下顺序（用户 2026-12-08 夜要求：勾「编辑」后可拖轨道换位）。

        轨道顺序不是纯显示问题：tracks[0] 就是**主视频**，它是「这个项目的身份」——
        项目文件里的 main、app_state 的 key、sig/ 下的信号缓存、机标作业全按它的路径走。
        所以只要 order[0] 不是原来的第一轨，就等于「换主视频」，必须走和删第一轨
        同一套身份搬迁；区别只有一条：**旧主视频不删**，它变成轨道表里的一条普通轨道。

        时间基：人标存的是时间轴时间，跟谁当主视频无关，所以一个数都不用动。
        机标（auto / coverage / detectedUntil）留在原主视频自己的状态条目里，新主视频从头扫
        （否则两台机位的机标会混成一份，见 CARRY_ON_MAIN_SWITCH 的注释）。
        order 是「旧下标的新排列」：order=[1,0] 表示原来的第二轨挪到第一位。
        """
        old = self._b_path(b)
        if not old or not os.path.isfile(old):
            return self._json({'ok': False, 'error': '没有打开视频'}, 400)
        old = os.path.abspath(old)
        st_old = get_state(old)
        trs = [dict(t) for t in normalize_tracks(st_old, old)]
        n = len(trs)
        try:
            order = [int(k) for k in (b.get('order') or [])]
        except (TypeError, ValueError):
            order = []
        if len(order) != n or sorted(order) != list(range(n)):
            return self._json({'ok': False,
                               'error': 'order 必须是 0..%d 的一个排列' % (n - 1)}, 400)
        if n < 2:
            return self._json({'ok': False, 'error': '只有一条视频轨道，没有顺序可调'}, 400)
        if order == list(range(n)):
            return self._json({'ok': True, 'changed': False})
        # 主视频还在第一位：只是副轨之间换了上下位置 → 原地重排就够，不用搬身份
        if order[0] == 0:
            with STATE_LOCK:
                st_old['tracks'] = [trs[k] for k in order]
            normalize_tracks(st_old, old)
            save_state()
            return self._json({'ok': True, 'changed': True, 'main': old, 'restart': False})
        new_main = os.path.abspath(trs[order[0]]['path'])
        if os.path.normcase(new_main) == os.path.normcase(old):
            return self._json({'ok': False, 'error': '新第一轨和原第一轨是同一个文件'}, 400)
        if not os.path.isfile(new_main):
            return self._json({'ok': False,
                               'error': '要接替的视频文件找不到了：%s' % trs[order[0]]['path']}, 400)
        # 原主视频的机标作业先停（它扫的是那条片子，主视频换掉之后没人看它了）
        self._kill_job_of(old)
        try:
            off_gap = float(trs[order[0]].get('offset') or 0.0) - \
                float(trs[0].get('offset') or 0.0)
        except (TypeError, ValueError):
            off_gap = 0.0
        rest = [trs[k] for k in order]          # 新轨道表：新主视频排第一，旧主视频还在里面
        st_new = get_state(new_main)
        with STATE_LOCK:
            for f in CARRY_ON_MAIN_SWITCH:
                if f in st_old:
                    v = st_old[f]
                    st_new[f] = list(v) if isinstance(v, list) else v
            st_new['tracks'] = rest
            st_new['_timebase'] = TIMEBASE
            st_new['ui'] = st_old.get('ui') or st_new.get('ui') or {}
            # 机标只认最早那条单应；rest[0]['courts'] 里其余几条原样留在轨道上
            st_new['court'] = ((rest[0].get('courts') or [{}])[0].get('court')
                               if (rest[0].get('courts') or []) else None)
            st_new['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
            # 原主视频从此只是「一条普通轨道」：它自己的状态条目里轨道表收缩成它自己，
            # 不然以后单独打开这部片子会把别的机位的轨道一起带出来
            st_old['tracks'] = [trs[0]]
        normalize_tracks(st_new, new_main)
        with PROJ_LOCK:
            is_proj = bool(PROJECT['main']) and \
                os.path.normcase(os.path.abspath(PROJECT['main'])) == os.path.normcase(old)
            if is_proj:
                PROJECT['main'] = new_main
        if is_proj:
            project_remember()
        save_state()
        out = self._open_video(new_main)
        if is_proj:
            project_write(force=True)     # 项目文件的 main 也要跟着改，否则刷新又回到旧主视频
        out['moved'] = trs[0].get('name') or os.path.basename(old)
        out['align_offset'] = round(off_gap, 3)
        out['order'] = order
        return self._json(out)

    def api_thumb(self, q):
        """时间轴缩略图：取某时刻一帧，缩到宽 w，落盘缓存后直接回 JPEG。"""
        path = self._q_path(q)
        if not path or not os.path.isfile(path):
            return self._json({'error': 'no video'}, 404)
        try:
            t = max(0.0, float((q.get('t') or ['0'])[0]))
            w = int(float((q.get('w') or ['160'])[0]))
        except (TypeError, ValueError):
            t, w = 0.0, 160
        w = max(64, min(480, w))
        # crop=x,y,w,h（都是 0~1 的归一化值）：有场地标定的轨道，缩略图要用裁剪后的画面
        crop = None
        try:
            cs = (q.get('crop') or [''])[0]
            if cs:
                v = [float(x) for x in cs.split(',')]
                if len(v) == 4 and v[2] > 0.01 and v[3] > 0.01:
                    crop = [max(0.0, min(1.0, v[0])), max(0.0, min(1.0, v[1])),
                            min(1.0, v[2]), min(1.0, v[3])]
        except (TypeError, ValueError):
            crop = None
        ckey = '' if not crop else '|%s' % ','.join('%.3f' % x for x in crop)
        k = hashlib.sha1(('%s|%.2f|%d%s' % (key_of(path), t, w, ckey)).encode()).hexdigest()[:20]
        out = _locate('thumb', path, name='%s.jpg' % k)
        if not out:
            return self._json({'error': '还没有打开项目：缩略图缓存只能写进项目文件夹'}, 409)
        if not (os.path.isfile(out) and os.path.getsize(out) > 300):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + '.%d.part.jpg' % threading.get_ident()
            vf = []
            if crop:
                vf.append('crop=iw*%.6f:ih*%.6f:iw*%.6f:ih*%.6f' % (crop[2], crop[3], crop[0], crop[1]))
            vf.append('scale=%d:-2:flags=fast_bilinear' % w)
            cmd = [FFMPEG, '-y', '-hide_banner', '-loglevel', 'error',
                   '-ss', '%.2f' % t, '-i', path, '-frames:v', '1',
                   '-vf', ','.join(vf), '-q:v', '7', tmp]
            try:
                subprocess.run(cmd, timeout=120, capture_output=True,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                if os.path.isfile(tmp) and os.path.getsize(tmp) > 300:
                    os.replace(tmp, out)
                elif os.path.isfile(tmp):
                    os.remove(tmp)
            except Exception as e:
                return self._json({'error': '抽帧失败：%s' % str(e)[:120]}, 500)
        if not os.path.isfile(out):
            return self._json({'error': '抽帧失败'}, 500)
        try:
            with open(out, 'rb') as f:
                data = f.read()
        except Exception:
            return self._json({'error': '读图失败'}, 500)
        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except Exception:
            pass

    def api_align(self, b):
        """把第 b 条轨道的一段声音，在第一视频的 ±win 范围内找最像的位置。

        比的是「响度的节奏」（梅尔带起音强度），不是波形逐点；见 _align_onset 上面的说明。
        返回 lag（秒）：新 offset = 旧 offset + lag。

        取样两处（开头 + 轨道 40% 处，轨道够长时）：两处都可靠且结果一致才报「高」，
        只一处可靠报「中」，都不行报「低」（前端遇到「低」不会改偏移）。
        """
        a = os.path.abspath(b.get('a') or '')
        bb = os.path.abspath(b.get('b') or '')
        if not (os.path.isfile(a) and os.path.isfile(bb)):
            return self._json({'ok': False, 'error': '视频路径无效'}, 400)
        try:
            t = float(b.get('t') or 0)       # 第一视频里「B 起点」当前大致对应的时刻
            win = max(0.5, min(30.0, float(b.get('win') or 5)))
            dur = max(3.0, min(30.0, float(b.get('dur') or 30)))
            total = float(b.get('len') or 0)  # 这条轨道的总长，用来挑第二个取样位置
        except (TypeError, ValueError):
            return self._json({'ok': False, 'error': '参数无效'}, 400)
        try:
            import numpy as np  # noqa: F401  （缺 numpy 时下面的函数会炸，这里先给个准话）
        except Exception:
            return self._json({'ok': False, 'error': '缺少 numpy，无法对齐'}, 500)
        try:
            r0 = _align_pair(a, bb, t, win, 0.0, dur)
        except ValueError as e:
            return self._json({'ok': False, 'error': str(e)}, 500)
        except Exception as e:
            return self._json({'ok': False, 'error': '取音频失败：%s' % str(e)[:160]}, 500)
        cands = [(0.0, r0[0], r0[1], r0[2])]          # (取样位置, lag, peak, margin)
        if total > 120.0 and dur < total * 0.6:
            q = min(total * 0.4, total - dur - 1.0)
            try:
                r1 = _align_pair(a, bb, t, win, q, dur)
            except Exception:
                r1 = None
            if r1:
                cands.append((q, r1[0], r1[1], r1[2]))
        good = [c for c in cands if c[2] >= 0.18 and c[3] >= 0.06]
        best = max(cands, key=lambda c: c[2] + c[3])
        lag, peak, margin = best[1], best[2], best[3]
        dis = None
        if len(cands) == 2:
            dis = abs(cands[0][1] - cands[1][1])      # 两处结果差多少
        if not good:
            conf = '低'
        elif len(good) == 2 and dis is not None and dis <= 0.2:
            conf = '高'
            lag = (good[0][1] + good[1][1]) / 2.0     # 两处一致，取平均更稳
        elif len(cands) == 1 and peak >= 0.25 and margin >= 0.10:
            conf = '高'
        else:
            conf = '中'
        return self._json(dict(ok=True, lag=round(lag, 4), peak=round(peak, 4),
                               margin=round(margin, 4),
                               dis=(None if dis is None else round(dis, 3)),
                               win=win, dur=dur, nwin=len(cands),
                               confidence=conf))

    # ---- 文件响应（支持 Range） ----
    def serve_file(self, path, stream=False):
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
        if path.lower().endswith('.mp4'):
            ctype = 'video/mp4'
        elif path.lower().endswith('.m4a'):
            ctype = 'audio/mp4'
        elif path.lower().endswith('.csv'):
            ctype = 'text/csv; charset=utf-8'
        rng = self.headers.get('Range')
        m = re.match(r'bytes=(\d*)-(\d*)$', (rng or '').strip()) if rng else None
        if not m:
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(size))
            self.send_header('Accept-Ranges', 'bytes')
            self.end_headers()
            with open(path, 'rb') as f:
                shutil.copyfileobj(f, self.wfile, 262144)
            return
        start = int(m.group(1)) if m.group(1) else 0
        end = int(m.group(2)) if m.group(2) else size - 1
        if start >= size or end < start:
            self.send_response(416)
            self.send_header('Content-Range', 'bytes */%d' % size)
            self.end_headers()
            return
        end = min(end, size - 1)
        self.send_response(206)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.send_header('Content-Length', str(end - start + 1))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        with open(path, 'rb') as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(262144, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except Exception:
                    break
                left -= len(chunk)


# ---------------- 局域网访问（主机名 / 防火墙） ----------------

def host_name():
    """本机 NetBIOS 名（去掉 FQDN 后缀），局域网用它比 IP 稳"""
    try:
        n = socket.gethostname()
    except Exception:
        return ''
    return n.split('.')[0]


def lan_ips():
    """本机在局域网里的 IPv4，出口网卡优先；只作备用显示"""
    out = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.settimeout(0.25)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith('127.'):
            out.append(ip)
    except Exception:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith('127.') and ip not in out:
                out.append(ip)
    except Exception:
        pass
    return out


def _fw_rule_name(port):
    return 'Badminton Rally Detect %d' % port


def is_local_addr(addr):
    """请求是否来自本机（回环，或本机任一网卡地址）"""
    if not addr:
        return False
    if addr.startswith('127.') or addr in ('::1', 'localhost'):
        return True
    try:
        return addr in lan_ips()
    except Exception:
        return False


def _fw_show(port):
    """规则是否存在。netsh show 在规则不存在时退出码不一定是 1，
    所以按输出里有没有我们的规则名判断（规则名是 ASCII，不受系统编码影响）。"""
    if os.name != 'nt':
        return False
    name = _fw_rule_name(port)
    try:
        r = subprocess.run(['netsh', 'advfirewall', 'firewall', 'show', 'rule',
                            'name=%s' % name],
                           capture_output=True, timeout=6)
        out = (r.stdout or b'') + (r.stderr or b'')
        return name.encode('ascii') in out
    except Exception:
        return False


def _fw_add(port):
    """放行入站 TCP。非管理员时通过 UAC 让 netsh 加规则。返回 True=已就绪。"""
    if os.name != 'nt':
        return True
    name = _fw_rule_name(port)
    args = ('advfirewall firewall add rule name="%s" dir=in action=allow '
            'protocol=TCP localport=%d' % (name, port))
    try:
        if ctypes.windll.shell32.IsUserAnAdmin() != 0:
            r = subprocess.run(['netsh', 'advfirewall', 'firewall', 'add', 'rule',
                                'name="%s"' % name, 'dir=in', 'action=allow',
                                'protocol=TCP', 'localport=%d' % port],
                               capture_output=True, timeout=8)
            return r.returncode == 0 or _fw_show(port)
    except Exception:
        pass
    try:
        rc = ctypes.windll.shell32.ShellExecuteW(None, 'runas', 'netsh.exe', args, None, 0)
        if rc <= 32:
            return False
        print('  已弹出 UAC 确认框，请点「是」以放行防火墙…')
        for _ in range(12):
            time.sleep(0.4)
            if _fw_show(port):
                return True
        return False
    except Exception as e:
        print('  防火墙规则添加失败：%s' % e)
        return False


def free_port(start=PORT_DEFAULT, tries=40):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST, p))
                return p
            except OSError:
                continue
    raise SystemExit('no free port')


class Server(ThreadingHTTPServer):
    allow_reuse_address = False


def already_running(port):
    try:
        import urllib.request
        with urllib.request.urlopen('http://%s:%d/api/state' % (LOOPBACK, port), timeout=1.2) as r:
            return b'"open"' in r.read(200)
    except Exception:
        return False


def acquire_server_lock():
    """默认实例的单实例锁（A9）：两个实例共用状态文件会互相抹数据。

    用 Windows 文件锁，进程退出自动释放；`--port` 指定的测试实例不加锁，
    方便离线实验独立跑。返回打开的文件对象（要一直持有），拿不到返回 None。
    """
    p = os.path.join(ROOT, '.server.lock')
    try:
        f = open(p, 'a+')
        import msvcrt
        f.seek(0)                     # 固定锁第 0 个字节，否则两个实例会锁到不同偏移
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            f.close()
            return None
        f.seek(0)
        f.truncate()
        f.write(str(os.getpid()))
        f.flush()
        return f
    except Exception as e:
        glog('[启动] 单实例锁不可用：%s' % e)
        return True           # 锁本身不可用时不阻止启动


def main():
    global STATE, STATE_FILE
    argv = sys.argv[1:]
    force_port = None
    for i, a in enumerate(argv):
        if a == '--port' and i + 1 < len(argv):
            try:
                force_port = int(argv[i + 1])
            except ValueError:
                pass
        elif a.startswith('--port='):
            try:
                force_port = int(a.split('=', 1)[1])
            except ValueError:
                pass
        if a == '--state' and i + 1 < len(argv):
            STATE_FILE = os.path.abspath(argv[i + 1])
        elif a.startswith('--state='):
            STATE_FILE = os.path.abspath(a.split('=', 1)[1])
    STATE = load_state()
    for _k in prune_empty_dead_states(STATE):
        print('状态清理：%s（视频不在了、也没有任何标注）' % _k)
    if force_port is None:      # 一次性名单只在真实实例上跑，测试端口别把名单吃掉
        _drop = apply_state_drop(STATE)
        for _k in _drop:
            print('状态清理（一次性名单）：%s' % _k)
        if _drop:
            save_state()        # 立刻落盘，别等下一次请求
    project_restore_on_start()          # 上次开着项目：把项目文件装回来
    no_fw = '--no-fw' in sys.argv
    # 只在跑默认端口时才「检测到已运行就打开浏览器」；支线/测试端口必须独立启动
    if force_port is None and already_running(PORT_DEFAULT):
        url = 'http://%s:%d/' % (LOOPBACK, PORT_DEFAULT)
        print('服务已在运行，直接打开：%s' % url)
        webbrowser.open(url)
        return
    _server_lock = None
    if force_port is None:
        _server_lock = acquire_server_lock()
        if not _server_lock:
            print('已有另一个实例在运行（.server.lock 被占用），本进程退出。')
            return
    port = force_port or free_port()

    # ---- 防火墙：只在规则不存在时加一次，之后启动零打扰 ----
    if not no_fw:
        if _fw_show(port):
            print('防火墙：入站 TCP %d 已放行（规则「%s」）' % (port, _fw_rule_name(port)))
        elif _fw_add(port):
            print('防火墙：已放行入站 TCP %d（规则「%s」）' % (port, _fw_rule_name(port)))
        else:
            print('防火墙：未能自动放行 —— 局域网设备可能连不上。')
            print('        可手动在「Windows Defender 防火墙 → 允许应用通过防火墙」里放行 Python，')
            print('        或以管理员身份执行：')
            print('        netsh advfirewall firewall add rule name="%s" dir=in action=allow '
                  'protocol=TCP localport=%d' % (_fw_rule_name(port), port))

    httpd = Server((HOST, port), Handler)
    threading.Thread(target=supervisor_loop, daemon=True).start()   # 缺口调度监督线程
    name = host_name()
    ips = lan_ips()
    print('')
    print('羽毛球视频回合自动检测 —— 服务已启动')
    print('  本机：    http://%s:%d/' % (LOOPBACK, port))
    if name:
        print('  局域网：  http://%s:%d/' % (name, port))
        if ips:
            print('            备用：http://%s:%d/' % (ips[0], port))
    elif ips:
        print('  局域网：  http://%s:%d/' % (ips[0], port))
    print('')
    print('关闭本窗口即停止服务。状态保存在 %s' % STATE_FILE)
    if '--no-browser' not in sys.argv:
        threading.Timer(0.7, lambda: webbrowser.open('http://%s:%d/' % (LOOPBACK, port))).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            for _job in list(JOBS.values()):
                _job.kill()
        except Exception:
            pass
        httpd.server_close()


if __name__ == '__main__':
    main()
