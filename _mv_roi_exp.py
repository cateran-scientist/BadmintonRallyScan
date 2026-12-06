"""离线实验：编码器运动矢量(MV)驱动的 ROI + 320 人形检测，对比全帧 640 基线。

不修改主流程，只读 annot.mp4 与 app_state.json 的球场标定。

实验组规则：
  - 遍历每一帧，读解码器导出的 MV；
  - 对每个已有的人（上一帧输出）统计其框内强运动块数：
      少于 K 个  -> 判定完全不动，继承上一帧的框和骨架，不做推理；
      达到 K 个  -> ROI = 上次框 ∪ 运动区，外扩后送 320 模型；
  - 有强运动但不属于任何已有人的区域 -> 新入场，立即 ROI 检测；
  - 每 N 帧整帧 640 重算一次（等价于直接复用基线结果，用于兜底与状态对齐）。

用法（需要 PyAV；本机装到临时目录，用 PYTHONPATH 引入）：
  set PYTHONPATH=%TEMP%\\avlib
  venv\\Scripts\\python.exe _mv_roi_exp.py --t0 0 --t1 20 --grid 1
  venv\\Scripts\\python.exe _mv_roi_exp.py --t0 0 --t1 170
"""
import argparse
import json
import math
import os
import sys
import tempfile
import time

import cv2
import numpy as np

import app_server as A
import rally_stream as rs

try:
    import av
    from av.sidedata.sidedata import Type as SDType
    from av.codec.context import Flags2
except ImportError:
    raise SystemExit('缺少 PyAV：先 pip install av，或用 PYTHONPATH 指向已安装目录')

MV_T = SDType.MOTION_VECTORS
ROOT = os.path.dirname(os.path.abspath(__file__))
VIDEO = os.path.join(ROOT, 'annot.mp4')
FPS = 30.0
W, H = 640, 360
PERSON_CONF = 0.12
MODEL320 = os.path.join(ROOT, 'models', 'yolov8n-pose-320.onnx')
CACHE_DIR = os.path.join(tempfile.gettempdir(), 'mv_roi_exp')


# ---------------------------------------------------------------- 基础工具
def log(s):
    print(s, flush=True)


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(items, thr=0.5):
    items = sorted(items, key=lambda z: -z[1])
    keep = []
    for it in items:
        if all(iou(it[0], k[0]) < thr for k in keep):
            keep.append(it)
    return keep


def rect_from_center(cx, cy, w, h):
    x0 = max(0.0, min(W - 2.0, cx - w / 2.0))
    y0 = max(0.0, min(H - 2.0, cy - h / 2.0))
    x1 = max(x0 + 8.0, min(float(W), cx + w / 2.0))
    y1 = max(y0 + 8.0, min(float(H), cy + h / 2.0))
    return [x0, y0, x1, y1]


def expand_rect(b, f, min_w=28, min_h=56):
    cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    w, h = max(min_w, (b[2] - b[0]) * f), max(min_h, (b[3] - b[1]) * f)
    return rect_from_center(cx, cy, w, h)


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / float(w), size / float(h))
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True)
    return np.ascontiguousarray(blob), r, dx, dy


def infer_canvas(canvas, size, sess, in_name):
    """对一张已经是 size×size 的画布推理，返回画布坐标系下的 [(bbox, score, kpts)]。"""
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True)
    out = sess.run(None, {in_name: np.ascontiguousarray(blob)})[0][0].T
    items = []
    for row in out:
        s = float(row[4])
        if s < PERSON_CONF:
            continue
        x, y, w, h = [float(v) for v in row[:4]]
        kp = []
        if len(row) >= 5 + 51:
            for k in range(17):
                kx, ky, kc = row[5 + k * 3: 8 + k * 3]
                kp.append([float(kx), float(ky), float(kc)])
        items.append(([x - w / 2, y - h / 2, x + w / 2, y + h / 2], s, kp))
    return nms(items)


# ---------------------------------------------------------------- 解码 + MV
def decode_range(t0, t1):
    """逐帧产出 (idx, t, gray640, mb)。

    mb 为 Nx4 float32：[cx, cy, dx, dy]，坐标/位移都已换算到 640×360 像素。
    """
    c = av.open(VIDEO)
    vs = c.streams.video[0]
    vs.codec_context.flags2 = Flags2.export_mvs
    sx = W / float(vs.codec_context.width)
    sy = H / float(vs.codec_context.height)
    if t0 > 0:
        c.seek(int(t0 * 1e6), stream=vs, backward=True)
    idx = 0
    try:
        for f in c.decode(vs):
            t = float(f.time or 0.0)
            if t < t0 - 1e-3:
                continue
            if t > t1:
                break
            g = f.to_ndarray(format='gray')
            if g.shape[1] != W or g.shape[0] != H:
                g = cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA)
            mb = np.zeros((0, 4), np.float32)
            sd = f.side_data
            if MV_T in sd.keys():
                a = sd.get(MV_T).to_ndarray()
                if len(a):
                    sc = np.maximum(a['motion_scale'].astype(np.float32), 1.0)
                    dx = a['motion_x'].astype(np.float32) / sc * sx
                    dy = a['motion_y'].astype(np.float32) / sc * sy
                    cx = (a['src_x'].astype(np.float32) + a['w'] / 2.0) * sx
                    cy = (a['src_y'].astype(np.float32) + a['h'] / 2.0) * sy
                    keep = (np.abs(dx) > 0.05) | (np.abs(dy) > 0.05)
                    if keep.any():
                        mb = np.stack([cx[keep], cy[keep], dx[keep], dy[keep]], 1)
            yield idx, t, g, mb
            idx += 1
    finally:
        c.close()


# ---------------------------------------------------------------- 基线
def baseline_pass(t0, t1, crop, poly, ground):
    rows = {}
    n = 0
    t_inf = 0.0
    t_dec = 0.0
    t_start = time.perf_counter()
    last = time.perf_counter()
    for idx, t, g, _mb in decode_range(t0, t1):
        t_dec += time.perf_counter() - last
        bgr = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        a = time.perf_counter()
        pr = A._detect_people_img(bgr, None, t, bands=False,
                                  crop=crop, poly=poly, ground=ground)
        t_inf += time.perf_counter() - a
        rows[idx] = [{'bbox': [p['bbox'][0] * W, p['bbox'][1] * H,
                               p['bbox'][2] * W, p['bbox'][3] * H],
                      'score': float(p['score']),
                      'kpts': [[k[0] * W, k[1] * H, k[2]] for k in (p.get('kpts') or [])]}
                     for p in (pr.get('people') or [])]
        n += 1
        if n % 300 == 0:
            el = time.perf_counter() - t_start
            log('    基线 %d 帧  %.1fs  %.1f ms/帧' % (n, el, el / n * 1000))
        last = time.perf_counter()
    log('  基线完成 %d 帧，解码 %.2f ms/帧，推理 %.2f ms/帧'
        % (n, t_dec / max(1, n) * 1000, t_inf / max(1, n) * 1000))
    return rows, {'frames': n,
                  'decode_ms': t_dec / max(1, n) * 1000,
                  'infer_ms': t_inf / max(1, n) * 1000}


# ---------------------------------------------------------------- MV 判定
def motion_count(mb, bbox, thr):
    if not len(mb):
        return 0
    x0, y0, x1, y1 = bbox
    m = (mb[:, 0] >= x0) & (mb[:, 0] <= x1) & (mb[:, 1] >= y0) & (mb[:, 1] <= y1)
    if not m.any():
        return 0
    sub = mb[m]
    return int((np.hypot(sub[:, 2], sub[:, 3]) > thr).sum())


def new_entry_rois(mb, thr, tracks):
    """强运动块聚成连通域，排除已有人的框，返回新入场 ROI。"""
    if not len(mb):
        return []
    strong = mb[np.hypot(mb[:, 2], mb[:, 3]) > thr]
    if not len(strong):
        return []
    gw, gh = 80, 45
    mask = np.zeros((gh, gw), np.uint8)
    gx = np.clip((strong[:, 0] / (W / float(gw))).astype(np.int32), 0, gw - 1)
    gy = np.clip((strong[:, 1] / (H / float(gh))).astype(np.int32), 0, gh - 1)
    mask[gy, gx] = 1
    guard = np.zeros((gh, gw), np.uint8)
    for tr in tracks:
        b = expand_rect(tr['bbox'], 1.05)
        cv2.rectangle(guard,
                      (int(b[0] / (W / float(gw))), int(b[1] / (H / float(gh)))),
                      (int(b[2] / (W / float(gw))), int(b[3] / (H / float(gh)))), 1, -1)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    mask[guard == 1] = 0
    # 画面上方 28% 生产流程本来就会丢弃，不在这里生成 ROI
    mask[:int(gh * 0.28), :] = 0
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    rois = []
    cw, ch = W / float(gw), H / float(gh)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        bw = (stats[i, cv2.CC_STAT_WIDTH] + 1) * cw
        bh = (stats[i, cv2.CC_STAT_HEIGHT] + 1) * ch
        if area < 12 or bh < 60 or bw < 24 or bh < bw * 1.1:
            continue
        x = stats[i, cv2.CC_STAT_LEFT] * cw
        y = stats[i, cv2.CC_STAT_TOP] * ch
        rois.append(expand_rect([x, y, x + bw, y + bh], 1.3))
    return rois


def layout(n):
    """把 n 个 ROI 摆进 320×320 画布的格子。"""
    if n <= 1:
        return [(0, 0, 320, 320)]
    if n == 2:
        return [(0, 0, 160, 320), (160, 0, 320, 320)]
    if n == 3:
        return [(0, 0, 107, 320), (107, 0, 213, 320), (213, 0, 320, 320)]
    return [(0, 0, 160, 160), (160, 0, 320, 160),
            (0, 160, 160, 320), (160, 160, 320, 320)]


def pack_rois(rois, frame):
    n = min(len(rois), 4)
    canvas = np.full((320, 320, 3), 114, np.uint8)
    trans = []
    for r, cell in zip(rois[:n], layout(n)):
        x0, y0, x1, y1 = [int(round(v)) for v in r]
        sub = frame[y0:y1, x0:x1]
        if sub.size == 0:
            trans.append(None)
            continue
        cx0, cy0, cx1, cy1 = cell
        cw, ch = cx1 - cx0, cy1 - cy0
        h, w = sub.shape[:2]
        s = min(cw / float(w), ch / float(h))
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        dx, dy = cx0 + (cw - nw) // 2, cy0 + (ch - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(sub, (nw, nh),
                                                    interpolation=cv2.INTER_LINEAR)
        trans.append({'s': s, 'dx': dx, 'dy': dy, 'ox': x0, 'oy': y0,
                      'w': x1 - x0, 'h': y1 - y0,
                      'cell': (cx0, cy0, cx1, cy1)})
    return canvas, trans


def map_back(items, trans):
    out = []
    for bbox, score, kp in items:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        slot = None
        for tr in trans:
            cx0, cy0, cx1, cy1 = tr['cell']
            if cx0 <= cx < cx1 and cy0 <= cy < cy1:
                slot = tr
                break
        if slot is None or slot['s'] <= 1e-6:
            continue
        s, dx, dy, ox, oy = slot['s'], slot['dx'], slot['dy'], slot['ox'], slot['oy']
        nb = [(bbox[0] - dx) / s + ox, (bbox[1] - dy) / s + oy,
              (bbox[2] - dx) / s + ox, (bbox[3] - dy) / s + oy]
        # 映射后中心明显跑出原裁切区的丢弃（跨格误检）
        ncx, ncy = (nb[0] + nb[2]) / 2.0, (nb[1] + nb[3]) / 2.0
        if not (ox - 12 <= ncx <= ox + slot['w'] + 12 and
                oy - 12 <= ncy <= oy + slot['h'] + 12):
            continue
        nkp = [[(k[0] - dx) / s + ox, (k[1] - dy) / s + oy, k[2]] for k in kp]
        out.append((nb, score, nkp))
    return out


# ---------------------------------------------------------------- 模拟
def foot_ok(bbox, ground):
    """与生产 _detect_people_img 相同的两道过滤：画面顶部 28% 以下、脚点在场地内。"""
    if bbox[3] < H * 0.28:
        return False
    if ground is not None and len(ground) >= 3:
        if cv2.pointPolygonTest(np.asarray(ground, np.float32),
                                ((bbox[0] + bbox[2]) / 2.0, bbox[3]), False) < 0:
            return False
    return True


def ema_box(old, new, a):
    return [old[i] * (1.0 - a) + new[i] * a for i in range(4)]


def size_ok(h0, h1, cfg):
    """物理约束：相邻帧框高变化不超过 max(相对上限×框高, 像素容差)。"""
    lim = cfg.get('hdiff', 0.0)
    if not lim:
        return True
    return abs(h1 - h0) <= max(lim * h0, cfg.get('hpx', 3.0))


UNITS_PER_M = rs.GR_H / 13.4


def foot_xy(bbox, hg):
    """框底中点经单应投到球场俯视坐标，单位与 GR_W/GR_H 一致。"""
    if hg is None:
        return None
    v = hg @ np.array([(bbox[0] + bbox[2]) / 2.0, bbox[3], 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def predict_foot(tr):
    f = tr.get('foot')
    if f is None:
        return None
    v = tr.get('vfoot') or (0.0, 0.0)
    return (f[0] + v[0], f[1] + v[1])


_TID = [0]


def new_track(bbox, score, kpts, cfg):
    """新建轨迹：记录固定窗口尺寸（fix 用）和初始平滑框（smooth 用）。"""
    b = [float(v) for v in bbox]
    ex = expand_rect(b, cfg.get('expand', 1.25))
    tr = {'bbox': b, 'score': float(score),
          'kpts': [list(k) for k in (kpts or [])],
          'miss': 0, 'fresh': False,
          'win': (ex[2] - ex[0], ex[3] - ex[1]),
          'sbox': list(b), 'id': _TID[0]}
    _TID[0] += 1
    return tr


def make_roi(tr, cfg):
    mode = cfg.get('window', 'move')
    if mode == 'smooth':
        # 位置和大小都走 EMA，ROI 不跟着逐帧框抖动
        return expand_rect(tr.get('sbox') or tr['bbox'], cfg['expand'])
    if mode == 'fix':
        # 窗口尺寸在关键帧/新建时定死，之后只平移
        w, h = tr.get('win') or (0.0, 0.0)
        if w > 0.0 and h > 0.0:
            cx = (tr['bbox'][0] + tr['bbox'][2]) / 2.0
            cy = (tr['bbox'][1] + tr['bbox'][3]) / 2.0
            return rect_from_center(cx, cy, w, h)
    return expand_rect(tr['bbox'], cfg['expand'])


def blend_keyframe(tracks, base, cfg):
    """关键帧软融合：640 结果当测量值，按 IoU 匹配后 EMA 修正，不整条替换轨迹。"""
    a = cfg.get('kf_alpha', 0.5)
    used = set()
    for tr in tracks:
        tr['fresh'] = False
    for tr in tracks:
        best, bi = 0.0, -1
        for j, p in enumerate(base):
            if j in used:
                continue
            v = iou(tr['bbox'], p['bbox'])
            if v > best:
                best, bi = v, j
        if bi < 0 or best < 0.3:
            continue
        p = base[bi]
        used.add(bi)
        tr['bbox'] = ema_box(tr['bbox'], p['bbox'], a)
        nkp = p.get('kpts') or []
        if len(nkp) == 17 and len(tr['kpts']) == 17:
            tr['kpts'] = [[o[0] * (1 - a) + q[0] * a,
                           o[1] * (1 - a) + q[1] * a,
                           o[2] * (1 - a) + q[2] * a]
                          for o, q in zip(tr['kpts'], nkp)]
        elif nkp:
            tr['kpts'] = [list(k) for k in nkp]
        tr['score'] = tr['score'] * (1 - a) + p['score'] * a
        tr['miss'] = 0
        tr['fresh'] = True
    for j, p in enumerate(base):
        if j in used:
            continue
        if any(iou(p['bbox'], tr['bbox']) > 0.4 for tr in tracks):
            continue
        tr = new_track(p['bbox'], p['score'], p['kpts'], cfg)
        tr['fresh'] = True
        tracks.append(tr)
    return tracks


def simulate(cfg, t0, t1, base_rows, sess320, in320, ground, hg):
    tracks = []
    out = {}
    t_inf = 0.0
    t_dec = 0.0
    t_start = time.perf_counter()
    last = time.perf_counter()
    n = 0
    n_inf = 0
    for idx, t, g, mb in decode_range(t0, t1):
        t_dec += time.perf_counter() - last
        frame = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        if idx == 0 or (cfg['N'] > 0 and idx % cfg['N'] == 0):
            base = base_rows.get(idx, [])
            old_tracks = tracks
            if cfg.get('kf') == 'blend' and tracks:
                tracks = blend_keyframe(tracks, base, cfg)
            else:
                tracks = [new_track(p['bbox'], p['score'], p['kpts'], cfg)
                          for p in base]
                # 关键帧重建时继承旧 id，避免每 N 帧身份断档
                if old_tracks:
                    used_old = set()
                    for tr in tracks:
                        best, bi = 0.0, -1
                        for j, ot in enumerate(old_tracks):
                            if j in used_old:
                                continue
                            v = iou(tr['bbox'], ot['bbox'])
                            if v > best:
                                best, bi = v, j
                        if bi >= 0 and best >= 0.5:
                            tr['id'] = old_tracks[bi]['id']
                            used_old.add(bi)
            if cfg.get('kf320'):
                # 关键帧：640 出框后，每个人再单独跑一张 320 精修位置和骨架
                for tr in tracks:
                    roi = expand_rect(tr['bbox'], cfg.get('expand', 1.25))
                    h0 = max(1.0, tr['bbox'][3] - tr['bbox'][1])
                    canvas, trans = pack_rois([roi], frame)
                    ta = time.perf_counter()
                    items = infer_canvas(canvas, 320, sess320, in320)
                    t_inf += time.perf_counter() - ta
                    n_inf += 1
                    ds = [d for d in map_back(items, trans)
                          if d[0][3] - d[0][1] >= 20 and foot_ok(d[0], ground)]
                    best, bi = 0.0, -1
                    for j, d in enumerate(ds):
                        v = iou(tr['bbox'], d[0])
                        if v > best:
                            best, bi = v, j
                    if bi >= 0 and best >= 0.3:
                        h1 = max(1.0, ds[bi][0][3] - ds[bi][0][1])
                        if size_ok(h0, h1, cfg):
                            tr['bbox'] = list(ds[bi][0])
                            tr['score'] = ds[bi][1]
                            tr['kpts'] = [list(k) for k in ds[bi][2]]
                            tr['fresh'] = True
            alpha = cfg.get('alpha', 0.35)
            for tr in tracks:
                tr['foot'] = foot_xy(tr['bbox'], hg)
                tr['vfoot'] = (0.0, 0.0)
                tr['sbox'] = ema_box(tr.get('sbox') or tr['bbox'], tr['bbox'], alpha)
            out[idx] = [dict(tr, key=True) for tr in tracks]
            n += 1
            last = time.perf_counter()
            continue

        rois = []
        moving = []
        for tr in tracks:
            tr['fresh'] = False
            c = motion_count(mb, tr['bbox'], cfg['thr'])
            if c >= cfg['K']:
                rois.append(make_roi(tr, cfg))
                moving.append(tr)
        rois += new_entry_rois(mb, cfg['thr'], tracks)

        dets = []
        if rois:
            if cfg.get('nopack'):
                groups = [[r] for r in rois]          # 每人单独一张 320
            else:
                groups = [rois[i:i + 4] for i in range(0, len(rois), 4)]
            for grp in groups:
                canvas, trans = pack_rois(grp, frame)
                a = time.perf_counter()
                items = infer_canvas(canvas, 320, sess320, in320)
                t_inf += time.perf_counter() - a
                n_inf += 1
                dets += map_back(items, trans)
            dets = nms(dets)
        dets = [d for d in dets if d[0][3] - d[0][1] >= 20 and foot_ok(d[0], ground)]

        used = set()
        drop = set()
        miou = cfg.get('match_iou', 0.25)
        hgate = cfg.get('hgate', 0.0)
        matched = {}
        if cfg.get('assoc') == 'foot' and hg is not None:
            # 按球场俯视坐标的预测脚点最近邻匹配，距离门按物理速度上限给
            gate = cfg.get('fgate', 8.0)
            pairs = []
            for ti, tr in enumerate(moving):
                pred = predict_foot(tr)
                if pred is None:
                    continue
                h0 = max(1.0, tr['bbox'][3] - tr['bbox'][1])
                for j, d in enumerate(dets):
                    f = foot_xy(d[0], hg)
                    if f is None:
                        continue
                    dist = math.hypot(f[0] - pred[0], f[1] - pred[1])
                    if dist > gate:
                        continue
                    if not size_ok(h0, max(1.0, d[0][3] - d[0][1]), cfg):
                        continue
                    pairs.append((dist, ti, j))
            pairs.sort()
            for dist, ti, j in pairs:
                if ti in matched or j in used:
                    continue
                matched[ti] = j
                used.add(j)
        else:
            for ti, tr in enumerate(moving):
                best, bi = 0.0, -1
                h0 = max(1.0, tr['bbox'][3] - tr['bbox'][1])
                for j, d in enumerate(dets):
                    if j in used:
                        continue
                    if hgate:
                        h1 = max(1.0, d[0][3] - d[0][1])
                        if min(h0, h1) / max(h0, h1) < hgate:
                            continue
                    if not size_ok(h0, max(1.0, d[0][3] - d[0][1]), cfg):
                        continue
                    v = iou(tr['bbox'], d[0])
                    if v > best:
                        best, bi = v, j
                if bi >= 0 and best >= miou:
                    matched[ti] = bi
                    used.add(bi)
        for ti, tr in enumerate(moving):
            j = matched.get(ti)
            if j is not None:
                tr['bbox'] = list(dets[j][0])
                tr['score'] = dets[j][1]
                tr['kpts'] = [list(k) for k in dets[j][2]]
                tr['miss'] = 0
                tr['fresh'] = True
            else:
                # 没匹配上就继承旧框；连续 5 帧都匹配不上才丢掉（防止幽灵框）
                tr['miss'] = tr.get('miss', 0) + 1
                if tr['miss'] >= 5:
                    drop.add(id(tr))
        if drop:
            tracks = [tr for tr in tracks if id(tr) not in drop]
        for j, d in enumerate(dets):
            if j in used or d[1] < 0.25:
                continue
            if any(iou(d[0], tr['bbox']) > 0.4 for tr in tracks):
                continue
            tr = new_track(d[0], d[1], d[2], cfg)
            tr['fresh'] = True
            tracks.append(tr)

        alpha = cfg.get('alpha', 0.35)
        vmax = cfg.get('vmax', 8.0) * UNITS_PER_M / FPS
        for tr in tracks:
            f = foot_xy(tr['bbox'], hg)
            if f is not None:
                pf = tr.get('foot')
                if pf is not None:
                    vx, vy = f[0] - pf[0], f[1] - pf[1]
                    sp = math.hypot(vx, vy)
                    if sp > vmax:
                        vx, vy = vx * vmax / sp, vy * vmax / sp
                    tr['vfoot'] = (vx, vy)
                else:
                    tr['vfoot'] = (0.0, 0.0)
                tr['foot'] = f
            tr['sbox'] = ema_box(tr.get('sbox') or tr['bbox'], tr['bbox'], alpha)

        rows = [{'bbox': list(tr['bbox']), 'score': tr['score'],
                 'kpts': [list(k) for k in tr['kpts']], 'fresh': tr.get('fresh', False),
                 'id': tr.get('id'), 'key': False}
                for tr in tracks]
        rows.sort(key=lambda r: -r['score'])
        keep = []
        for r in rows:
            if all(iou(r['bbox'], k['bbox']) < 0.5 for k in keep):
                keep.append(r)
        out[idx] = keep
        n += 1
        last = time.perf_counter()
        if n % 300 == 0:
            el = time.perf_counter() - t_start
            log('    %s %d 帧  %.1fs  %.1f ms/帧  推理 %d 次'
                % (cfg['tag'], n, el, el / n * 1000, n_inf))
    el = time.perf_counter() - t_start
    log('  %s 完成 %d 帧：解码 %.2f + 推理 %.2f ms/帧，实时 %.2f 倍'
        % (cfg['tag'], n, t_dec / max(1, n) * 1000, t_inf / max(1, n) * 1000,
           1.0 / (30.0 * el / max(1, n))))
    return out, {'frames': n, 'wall_s': el,
                 'decode_ms': t_dec / max(1, n) * 1000,
                 'infer_ms': t_inf / max(1, n) * 1000,
                 'infer_calls': n_inf,
                 'realtime': 1.0 / (30.0 * el / max(1, n))}


# ---------------------------------------------------------------- 指标
def build_chains(rows, iou_thr=0.5):
    chains = []
    prev = []
    for idx in sorted(rows):
        per = rows[idx]
        cur = []
        used = set()
        for p, ch in prev:
            best, bi = 0.0, -1
            for j, q in enumerate(per):
                if j in used:
                    continue
                v = iou(p['bbox'], q['bbox'])
                if v > best:
                    best, bi = v, j
            if bi >= 0 and best >= iou_thr:
                ch.append(per[bi])
                used.add(bi)
                cur.append((per[bi], ch))
        for j, q in enumerate(per):
            if j not in used:
                ch = [q]
                chains.append(ch)
                cur.append((q, ch))
        prev = cur
    return chains


def metrics(rows, hground):
    chains = build_chains(rows)
    acc = []
    wd = []
    jumps = []
    low = 0
    total = 0
    acc_far = []
    wd_far = []

    def is_far(p):
        if hground is None:
            return (p['bbox'][3] - p['bbox'][1]) < H * 0.30
        v = hground @ np.array([(p['bbox'][0] + p['bbox'][2]) / 2, p['bbox'][3], 1.0])
        if abs(v[2]) < 1e-9:
            return False
        return (v[1] / v[2]) > rs.GR_H / 2.0

    for ch in chains:
        for a, b, c in zip(ch, ch[1:], ch[2:]):
            for i in range(17):
                if a['kpts'][i][2] > 0.3 and b['kpts'][i][2] > 0.3 and c['kpts'][i][2] > 0.3:
                    v = math.hypot(a['kpts'][i][0] - 2 * b['kpts'][i][0] + c['kpts'][i][0],
                                   a['kpts'][i][1] - 2 * b['kpts'][i][1] + c['kpts'][i][1])
                    acc.append(v)
                    if is_far(b):
                        acc_far.append(v)
        for a, b in zip(ch, ch[1:]):
            ah = max(1.0, a['bbox'][3] - a['bbox'][1])
            bh = max(1.0, b['bbox'][3] - b['bbox'][1])
            if a['kpts'][5][2] > 0.3 and a['kpts'][6][2] > 0.3:
                wa = abs(a['kpts'][5][0] - a['kpts'][6][0]) / ah
            else:
                wa = None
            if b['kpts'][5][2] > 0.3 and b['kpts'][6][2] > 0.3:
                wb = abs(b['kpts'][5][0] - b['kpts'][6][0]) / bh
            else:
                wb = None
            if wa is not None and wb is not None:
                wd.append(abs(wa - wb))
                if is_far(b):
                    wd_far.append(abs(wa - wb))
            acx, acy = (a['bbox'][0] + a['bbox'][2]) / 2, (a['bbox'][1] + a['bbox'][3]) / 2
            bcx, bcy = (b['bbox'][0] + b['bbox'][2]) / 2, (b['bbox'][1] + b['bbox'][3]) / 2
            jumps.append(math.hypot(bcx - acx, bcy - acy))
        for p in ch:
            for k in p['kpts']:
                total += 1
                if k[2] < 0.3:
                    low += 1

    def mean(x):
        return float(np.mean(x)) if x else 0.0

    def p95(x):
        return float(np.percentile(x, 95)) if x else 0.0

    def mx(x):
        return float(np.max(x)) if x else 0.0

    return {'accel': mean(acc), 'accel_far': mean(acc_far),
            'accel_p95': p95(acc), 'accel_far_p95': p95(acc_far),
            'width_delta': mean(wd), 'width_delta_far': mean(wd_far),
            'center_jump': mean(jumps),
            'center_jump_p95': p95(jumps), 'center_jump_max': mx(jumps),
            'lowconf': low / max(1, total),
            'people': sum(len(v) for v in rows.values()),
            'tracks': len(chains)}


def diag_jumps(rows, cfg):
    """复刻评测链，输出中心跳最大的若干次及其上下文。"""
    chains = []
    prev = []
    for idx in sorted(rows):
        per = rows[idx]
        cur = []
        used = set()
        for p, ch in prev:
            best, bi = 0.0, -1
            for j, q in enumerate(per):
                if j in used:
                    continue
                v = iou(p['bbox'], q['bbox'])
                if v > best:
                    best, bi = v, j
            if bi >= 0 and best >= 0.5:
                ch.append((idx, per[bi]))
                used.add(bi)
                cur.append((per[bi], ch))
        for j, q in enumerate(per):
            if j not in used:
                ch = [(idx, q)]
                chains.append(ch)
                cur.append((q, ch))
        prev = cur

    N = cfg['N']

    def is_key(i):
        return i == 0 or (N > 0 and i % N == 0)

    js = []
    for ch in chains:
        for (ia, a), (ib, b) in zip(ch, ch[1:]):
            d = math.hypot((a['bbox'][0] + a['bbox'][2]) / 2 - (b['bbox'][0] + b['bbox'][2]) / 2,
                           (a['bbox'][1] + a['bbox'][3]) / 2 - (b['bbox'][1] + b['bbox'][3]) / 2)
            js.append((d, ia, ib, a, b))
    if not js:
        return
    ds = [z[0] for z in js]
    big = [z for z in js if z[0] >= 5.0]
    same = [z for z in big if z[3].get('id') == z[4].get('id')]
    keyb = [z for z in big if is_key(z[2]) or is_key(z[1])]
    log('  中心跳诊断：%d 对，均值 %.2f p95 %.2f 最大 %.2f；>5px %d 次（同 id %d，跨关键帧 %d）'
        % (len(ds), float(np.mean(ds)), float(np.percentile(ds, 95)), max(ds),
           len(big), len(same), len(keyb)))
    for tag, sub in (('同 id', [z[0] for z in js if z[3].get('id') == z[4].get('id')]),
                     ('跨 id', [z[0] for z in js if z[3].get('id') != z[4].get('id')])):
        if sub:
            log('    %s 跳变：%d 对，均值 %.2f p95 %.2f 最大 %.2f'
                % (tag, len(sub), float(np.mean(sub)), float(np.percentile(sub, 95)),
                   max(sub)))
    for d, ia, ib, a, b in sorted(js, key=lambda z: -z[0])[:15]:
        log('    %5.1fpx 帧 %d→%d id %s→%s 同id %s 关键帧 %s/%s fresh %s/%s 框高 %.0f/%.0f'
            % (d, ia, ib, a.get('id'), b.get('id'), a.get('id') == b.get('id'),
               is_key(ia), is_key(ib), a.get('fresh'), b.get('fresh'),
               a['bbox'][3] - a['bbox'][1], b['bbox'][3] - b['bbox'][1]))


def compare(base, out):
    tot_b = 0
    hit = 0
    n_out = 0
    n_out_hit = 0
    ds = []
    dfs = []
    extra = 0
    extra_high = 0
    matched_out = {}
    for idx in sorted(base):
        bp = base[idx]
        op = out.get(idx, [])
        tot_b += len(bp)
        n_out += len(op)
        used = set()
        keep = []
        for b in bp:
            best, bi = 0.0, -1
            for j, o in enumerate(op):
                if j in used:
                    continue
                v = iou(b['bbox'], o['bbox'])
                if v > best:
                    best, bi = v, j
            if bi >= 0 and best >= 0.5:
                hit += 1
                n_out_hit += 1
                used.add(bi)
                ds.append(op[bi]['score'] - b['score'])
                keep.append(op[bi])
                if op[bi].get('fresh'):
                    dfs.append(op[bi]['score'] - b['score'])
        for j, o in enumerate(op):
            if j in used:
                continue
            extra += 1
            if o['score'] >= 0.6:
                extra_high += 1
        matched_out[idx] = keep
    nf = max(1, len(base))
    return {'detect_rate': hit / max(1, tot_b),
            'matched_ratio': n_out_hit / max(1, n_out),
            'score_delta': float(np.mean(ds)) if ds else 0.0,
            'delta_fresh': float(np.mean(dfs)) if dfs else 0.0,
            'extra_per_frame': extra / float(nf),
            'extra_high_per_frame': extra_high / float(nf),
            'base_people': tot_b, 'out_people': n_out,
            'matched_rows': matched_out}


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=170.0)
    ap.add_argument('--grid', type=int, default=1, help='1=主网格,2=扩展网格,3=窗口策略,4=单人320,5=单人320加密关键帧,6=关键帧软融合,7=关键帧640+每人320,8=关联约束,9=收紧尺寸门,10=物理尺寸约束,11=球场脚点关联')
    ap.add_argument('--diag', action='store_true', help='只跑最优配置并诊断中心跳')
    args = ap.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)
    tag = '%.0f_%.0f' % (args.t0, args.t1)
    base_file = os.path.join(CACHE_DIR, 'base_%s.json' % tag)

    st = A.load_state().get(A.key_of(VIDEO)) or {}
    court = st.get('court')
    det = rs._court_det_region(court, W, H) if court else None
    if det is None:
        raise SystemExit('球场标定不可用，无法复现生产裁切')
    crop, poly, ground = det
    hg = rs._ground_homography(court, W, H) if court else None
    log('球场裁切 %s' % ([round(float(v), 1) for v in crop],))

    if os.path.isfile(base_file):
        log('读取基线缓存 %s' % base_file)
        with open(base_file, encoding='utf-8') as f:
            raw = json.load(f)
        base = {int(k): v for k, v in raw['rows'].items()}
        btime = raw['timing']
    else:
        log('基线：全帧 640，每帧推理 …')
        base, btime = baseline_pass(args.t0, args.t1, crop, poly, ground)
        with open(base_file, 'w', encoding='utf-8') as f:
            json.dump({'rows': {str(k): v for k, v in base.items()},
                       'timing': btime}, f)
    bm = metrics(base, hg)
    log('基线指标: 人数=%d 加速度=%.3f(远区 %.3f) 肩宽抖=%.4f 中心跳=%.2f 低置信=%.3f'
        % (bm['people'], bm['accel'], bm['accel_far'], bm['width_delta'],
           bm['center_jump'], bm['lowconf']))

    sess320 = A._mk_session(MODEL320)
    in320 = sess320.get_inputs()[0].name

    if args.diag:
        dcfg = {'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
                'nopack': True, 'kf320': True, 'hgate': 0.75, 'tag': 'diag+hg75'}
        log('— 诊断 %s' % dcfg['tag'])
        dout, _dt = simulate(dcfg, args.t0, args.t1, base, sess320, in320, ground, hg)
        diag_jumps(dout, dcfg)
        return

    grid = []
    if args.grid == 11:
        # 球场脚点最近邻 + 速度预测，距离门按物理速度上限给（约 0.30/0.41/0.51 m）
        bc = {'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
              'nopack': True, 'kf320': True, 'hdiff': 0.10, 'assoc': 'foot'}
        for g in (6.0, 8.0, 10.0):
            grid.append(dict(bc, fgate=g))
        grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
                     'nopack': True, 'kf320': True, 'hdiff': 0.10})
    elif args.grid == 10:
        # 物理约束：相邻帧框高变化上限 10%/15%/20%，另加 3px 容差
        bc = {'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
              'nopack': True, 'kf320': True}
        for d in (0.10, 0.15, 0.20):
            grid.append(dict(bc, hdiff=d))
    elif args.grid == 9:
        # 残余跳变的高度比集中在 0.66~0.72，收紧尺寸门
        bc = {'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
              'nopack': True, 'kf320': True}
        grid.append(dict(bc, hgate=0.75))
        grid.append(dict(bc, hgate=0.75, match_iou=0.4))
        grid.append(dict(bc, hgate=0.75, expand=1.1))
    elif args.grid == 8:
        # 中心跳来源诊断后的关联约束：提高匹配 IoU / 拒绝尺寸突变
        bc = {'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
              'nopack': True, 'kf320': True}
        grid.append(dict(bc, match_iou=0.4))
        grid.append(dict(bc, hgate=0.65))
        grid.append(dict(bc, match_iou=0.4, hgate=0.65))
        grid.append(dict(bc, window='smooth'))
    elif args.grid == 7:
        # 关键帧：640 出框后，每人再跑一张 320 精修；另留一组旧行为作对照
        for ex in (1.25, 1.35):
            grid.append({'thr': 4.0, 'K': 4, 'expand': ex, 'N': 10,
                         'nopack': True, 'kf320': True})
        grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 20,
                     'nopack': True, 'kf320': True})
        grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10, 'nopack': True})
    elif args.grid == 6:
        # 关键帧软融合：640 结果做匹配+EMA 修正，不硬替换轨迹
        for a in (0.35, 0.5, 0.7):
            grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
                         'nopack': True, 'kf': 'blend', 'kf_alpha': a})
        grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 20,
                     'nopack': True, 'kf': 'blend', 'kf_alpha': 0.5})
    elif args.grid == 5:
        # 平滑优先：加密/取消 640 关键帧，全部每人单独 320
        for N in (8, 6, 5, 3, 2, 0):
            grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': N, 'nopack': True})
    elif args.grid == 4:
        # 每人单独一张 320（不拼图），补齐外扩/窗口/N/阈值
        for ex in (1.35, 1.5):
            grid.append({'thr': 4.0, 'K': 4, 'expand': ex, 'N': 10, 'nopack': True})
        for mode in ('fix', 'smooth'):
            grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': 10,
                         'nopack': True, 'window': mode})
        for N in (20, 30):
            grid.append({'thr': 4.0, 'K': 4, 'expand': 1.25, 'N': N, 'nopack': True})
        grid.append({'thr': 2.0, 'K': 4, 'expand': 1.25, 'N': 10, 'nopack': True})
    elif args.grid == 3:
        # 窗口策略对比：只平移 / 平滑窗口 / 单人独占 320
        for ex in (1.5, 1.75):
            grid.append({'thr': 4.0, 'K': 4, 'expand': ex, 'N': 10, 'window': 'move'})
        for ex in (1.25, 1.5):
            grid.append({'thr': 4.0, 'K': 4, 'expand': ex, 'N': 10, 'window': 'fix'})
        for ex in (1.25, 1.5):
            grid.append({'thr': 4.0, 'K': 4, 'expand': ex, 'N': 10,
                         'window': 'smooth', 'alpha': 0.35})
        for thr, k in ((1.0, 1), (4.0, 4)):
            grid.append({'thr': thr, 'K': k, 'expand': 1.25, 'N': 10, 'nopack': True})
    else:
        for thr in (1.0, 2.0, 4.0):
            for k in (1, 2, 4):
                grid.append({'thr': thr, 'K': k, 'expand': 1.25, 'N': 10})
        if args.grid == 2:
            # 整帧间隔 N 直接决定「检测率」上限：关键帧等价基线，N 越小越接近 100%
            for N in (3, 5, 20, 30):
                for ex in (1.15, 1.35):
                    grid.append({'thr': 4.0, 'K': 4, 'expand': ex, 'N': N})

    results = []
    for cfg in grid:
        mode = cfg.get('window', 'move')
        if cfg.get('nopack'):
            mode += '+nopack'
        if cfg.get('match_iou'):
            mode += '+miou%.2f' % cfg['match_iou']
        if cfg.get('hgate'):
            mode += '+hg%.2f' % cfg['hgate']
        if cfg.get('assoc') == 'foot':
            mode += '+foot%.0f' % cfg.get('fgate', 8.0)
        if cfg.get('hdiff'):
            mode += '+hd%.2f' % cfg['hdiff']
        if cfg.get('kf320'):
            mode += '+kf320'
        if cfg.get('kf') == 'blend':
            mode += '+blend%.2f' % cfg.get('kf_alpha', 0.5)
        cfg['tag'] = '%s thr=%.1f K=%d ex=%.2f N=%s' % (
            mode, cfg['thr'], cfg['K'], cfg['expand'],
            cfg['N'] if cfg['N'] > 0 else '仅首帧')
        log('— 配置 %s' % cfg['tag'])
        out, timing = simulate(cfg, args.t0, args.t1, base, sess320, in320, ground, hg)
        cm = compare(base, out)
        om = metrics(cm['matched_rows'], hg)
        cfg['detect_rate'] = round(cm['detect_rate'], 5)
        cfg['matched_ratio'] = round(cm['matched_ratio'], 5)
        cfg['score_delta'] = round(cm['score_delta'], 4)
        cfg['delta_fresh'] = round(cm['delta_fresh'], 4)
        cfg['extra'] = round(cm['extra_per_frame'], 3)
        cfg['extra_high'] = round(cm['extra_high_per_frame'], 3)
        cfg['timing'] = timing
        cfg['metrics'] = om
        cfg['base_people'] = cm['base_people']
        cfg['out_people'] = cm['out_people']
        results.append(cfg)
        log('    检测率 %.4f 多检出 %.2f/帧(高置信 %.2f) 概率Δ%+.4f(仅刷新 %+.4f) '
            '加速度 %.3f/远区 %.3f(p95 %.2f/%.2f) 肩宽抖 %.4f/远区 %.4f '
            '中心跳 %.2f(p95 %.2f max %.2f) 低置信 %.3f  '
            '%.1f ms/帧 %.2f 倍实时'
            % (cm['detect_rate'], cm['extra_per_frame'], cm['extra_high_per_frame'],
               cm['score_delta'], cm['delta_fresh'],
               om['accel'], om['accel_far'], om['accel_p95'], om['accel_far_p95'],
               om['width_delta'], om['width_delta_far'],
               om['center_jump'], om['center_jump_p95'], om['center_jump_max'],
               om['lowconf'], timing['decode_ms'] + timing['infer_ms'],
               timing['realtime']))

    out_file = os.path.join(CACHE_DIR, 'sweep_%s_g%d.json' % (tag, args.grid))
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump({'baseline': {'metrics': bm, 'timing': btime}, 'configs': results},
                  f, ensure_ascii=False, indent=1)
    log('结果已存 %s' % out_file)


if __name__ == '__main__':
    main()
