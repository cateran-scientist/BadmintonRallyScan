# -*- coding: utf-8 -*-
"""第二步人形精修的公共实现（2026-12-10 从 pose_exp.py 原样抽出）。

为什么要有这个模块：
  第二步（每个第一步框裁图 → 320 / 256 模型精修 → 骨架去重 → 脚点）原来只活在
  `pose_exp.py` 这个离线实验脚本里。现在生产机标扫描（`rally_stream.DetectJob`）也要
  跑同一条流水线，如果再抄一份，去重门槛 / 脚点口径就会变成三份（页面一份、
  pose_exp 一份、扫描一份），迟早分叉。所以这里只留**一份**，三方都引用它。

口径来源（都不许在这里擅改）：
  · 去重门槛 DEDUP_CONT / DEDUP_TRANS / DEDUP_SHAPE / NT_CONT —— README「人形追踪」
  · 脚点 FOOT_TORSO_K = 2.83 —— 任务书 §34
  · 裁图外扩 CROP_EXPAND = 1.25、conf 门槛 PERSON_CONF = 0.12 —— pose_exp.py 原值

本模块**不做**追踪（匈牙利 / 物理极限 / 出生门都在页面 `trackRows` 里），
只负责「一帧 → 这一帧每个变体的检测列表」。
"""
import math
import time

import cv2
import numpy as np

# ---- 画面尺寸：机标扫描与离线实验都用 640×360 做第一步 ----
W, H = 640, 360
VID_W, VID_H = 1920, 1080
PERSON_CONF = 0.12
IOU_NMS = 0.5
CROP_EXPAND = 1.25        # 人体框外扩倍数；MMPose/常见 top-down 流程默认 1.25

VARIANTS = ['ylp640_320', 'ylp640_256']
TITLES = {
    'ylp640_half320': 'YLP640+0.5*YLP320',
    'ylp640_320': 'YLP640+YLP320',
    'ylp640_256': 'YLP640+YLP256',
    'ylp640_mpp256': 'YLP640+MPP256',
}
MODEL_FILES = {
    640: 'yolov8n-pose.onnx',
    320: 'yolov8n-pose-320.onnx',
    256: 'yolov8n-pose-256.onnx',
}

# ============ 同帧去重：两个框是不是同一个身体（2026-12-09 用户拍板） ============
# 第二步按每个第一步框分别裁图精修，各裁图互相看不见 ⇒ 同一个人在**同一帧**会拿到
# 两个框（全身 + 半身），框重合度却只有 0.33~0.50（小框整个被包住时交并比最大就是
# 面积比），所以交并比 0.5 永远压不掉，只能用骨架判。
#   躯干 = 肩中点(5,6) → 髋中点(11,12)，四点都 conf ≥0.4、躯干长 >3 px
#   整体平移 = 两个躯干中心的距离 ÷ 两框里较高的那个（同人 ≤0.024 / 异人 ≥0.128）
#   形状差   = 各关节先减躯干中心、再除躯干长，逐点差的均值（同人 ≤0.103 / 异人 ≥0.128）
#   判据：平移 ≤0.06 且 形状差 ≤0.12 ⇒ 同一个身体，丢分数低的那个
#   躯干算不出（髋被挡）⇒ 与同帧任何框的包含度都 < 0.60 才保留，否则丢弃
#     （README 2026-12-10 用户拍板：宁可误杀，也不许留下重合骨架）
DEDUP_CMIN = 0.4
DEDUP_CONT = 0.5        # 包含度必须**严格大于**它才比骨架（README 2026-12-10 口径）
DEDUP_TRANS = 0.06
DEDUP_SHAPE = 0.12
NT_CONT = 0.60          # 躯干算不出时的几何门槛：与同帧任何框的包含度都 < 它才保留
FOOT_TORSO_K = 2.83     # 框底 = 肩中点 y + K×躯干长（完整人形 18597 条实测中位 2.826）


def letterbox(img, size):
    h, w = img.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (size, size), swapRB=True)
    return np.ascontiguousarray(blob), r, dx, dy


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def nms(items, thr=IOU_NMS):
    items = sorted(items, key=lambda z: -z[1])
    keep = []
    for it in items:
        if all(iou(it[0], k[0]) < thr for k in keep):
            keep.append(it)
    return keep


def _torso(kp):
    """返回 (躯干中心, 躯干长)，单位 640×360 像素；算不出返回 None。

    kp 两种口径都见过：第二步落盘的是归一化 0~1，第一步内部用的是 640×360 像素。
    这里按数值大小自动判断（归一化坐标不可能 >1.5），避免两处调用各写一份。
    """
    if not kp or len(kp) < 17:
        return None
    for i in (5, 6, 11, 12):
        if kp[i][2] < DEDUP_CMIN:
            return None
    sx = W if max(abs(kp[i][0]) for i in range(17)) <= 1.5 else 1.0
    sy = H if max(abs(kp[i][1]) for i in range(17)) <= 1.5 else 1.0
    sh = ((kp[5][0] + kp[6][0]) / 2 * sx, (kp[5][1] + kp[6][1]) / 2 * sy)
    hp = ((kp[11][0] + kp[12][0]) / 2 * sx, (kp[11][1] + kp[12][1]) / 2 * sy)
    L = math.hypot(sh[0] - hp[0], sh[1] - hp[1])
    if L <= 3:
        return None
    return ((sh[0] + hp[0]) / 2, (sh[1] + hp[1]) / 2), L


def _box_h_px(b):
    """框高，统一换算成 640×360 像素。

    ★ 2026-12-10 修：这里原先无条件 ×H，但 pose_exp 内部传给去重的框是 640×360 像素
    （只有落盘时才是归一化），于是「平移 ÷ 框高」被放大了 360 倍，判据等于没生效。
    归一化框的高 ≤1、像素框的高是几十像素，按数值大小判断即可。
    """
    h = b[3] - b[1]
    return h * H if h <= 1.5 else h


def _skel_same(a, b, ta, tb):
    """两个框的骨架是不是同一帧的同一个身体。返回 (same, trans, shape, shared)。"""
    ka, kb = a['kpts'], b['kpts']
    Hpx = max(_box_h_px(a['bbox']), _box_h_px(b['bbox']))
    if Hpx <= 1:
        return False, 9.0, 9.0, 0
    shared = [j for j in range(17) if ka[j][2] >= DEDUP_CMIN and kb[j][2] >= DEDUP_CMIN]
    ca, La = ta
    cb, Lb = tb
    trans = math.hypot(ca[0] - cb[0], ca[1] - cb[1]) / Hpx
    if len(shared) < 4:
        return False, trans, 9.0, len(shared)
    s = 0.0
    for j in shared:
        ax, ay = ka[j][0] * W, ka[j][1] * H
        bx, by = kb[j][0] * W, kb[j][1] * H
        s += math.hypot((ax - ca[0]) / La - (bx - cb[0]) / Lb,
                        (ay - ca[1]) / La - (by - cb[1]) / Lb)
    shape = s / len(shared)
    return (trans <= DEDUP_TRANS and shape <= DEDUP_SHAPE), trans, shape, len(shared)


def dedup_skel(people):
    """第二步精修后的同帧去重（取代 NMS 0.5）。返回 (keep, killed)。"""
    keep, killed = [], []
    torso = {}
    for p in people:
        torso[id(p)] = _torso(p.get('kpts'))
    area = lambda b: max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    order = sorted(range(len(people)), key=lambda i: -people[i]['score'])
    for i in order:
        a = people[i]
        if not a.get('kpts') or len(a['kpts']) < 17:
            keep.append(i)          # 没有骨架的老数据：无从判断，保留
            continue
        if torso[id(a)] is None:
            # ★ README 2026-12-10 口径：躯干算不出时，与同帧**任何框**的包含度都 < 0.60 才保留，
            #   否则丢弃（宁可误杀，也不许留下重合骨架）。实测全片 20 个这类框：
            #   11 个（0:57.60~0:57.93 张华弯腰捡球）包含度 ≤0.384 全留，9 个包含度 0.935~1.0 全丢。
            ba, aa = a['bbox'], area(a['bbox'])
            mc = 0.0
            if aa > 0:
                for b in people:
                    if b is a:
                        continue
                    bb = b['bbox']
                    ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
                    iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
                    if ix <= 0 or iy <= 0:
                        continue
                    mc = max(mc, (ix * iy) / min(aa, area(bb)))
            if mc >= NT_CONT:
                killed.append((a, 'no_torso_dup', mc))
            else:
                keep.append(i)
            continue
        ba, aa = a['bbox'], area(a['bbox'])
        if aa <= 0:
            killed.append((a, 'zero_area'))
            continue
        hit = None
        for j in keep:
            b = people[j]
            bb = b['bbox']
            ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
            iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
            if ix <= 0 or iy <= 0:
                continue
            if (ix * iy) / min(aa, area(bb)) <= DEDUP_CONT:
                continue
            if torso[id(b)] is None:
                continue        # 保留下来的无躯干框无从比骨架 ⇒ 不判同一人
            same, trans, shape, shared = _skel_same(a, b, torso[id(a)], torso[id(b)])
            if not same:
                continue
            hit = (a, 'skel', trans, shape, shared)
            break
        if hit:
            killed.append(hit)
        else:
            keep.append(i)
    keep.sort()
    return [people[i] for i in keep], killed


def foot_pt_est(bbox, kp):
    """脚点：两踝可信 ⇒ 老口径（框底 − 半踝高差）；踝缺失（半框人形）⇒ 用骨架估
    全框人形的框底线（肩中点 y + 2.83×躯干长），因为截断框的框底不是脚。
    返回 (x, y) 整帧像素。口径与页面 poseFootOf 一致。"""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    tx = (x1 + x2) / 2.0
    if kp:
        xs = [kp[i][0] for i in (5, 6, 11, 12) if kp[i][2] >= 0.2]
        if len(xs) >= 2:
            tx = sum(xs) / len(xs)
    if kp and len(kp) > 16 and kp[15][2] >= 0.2 and kp[16][2] >= 0.2:
        a = abs(kp[15][1] - kp[16][1]) / 2.0
        return tx, y2 - a
    t = _torso(kp) if kp else None
    if t:
        return tx, t[0][1] + FOOT_TORSO_K * t[1]
    return tx, y2


class YoloPose:
    """OpenVINO 跑 YOLOv8n-pose。GPU 优先，编译失败退回 CPU。"""

    def __init__(self, path, size, device='GPU'):
        import openvino as ov
        self.size = size
        self.core = ov.Core()
        model = self.core.read_model(str(path))
        cfg = {'INFERENCE_PRECISION_HINT': 'f16'} if device == 'GPU' else {}
        try:
            self.cm = self.core.compile_model(model, device, cfg)
        except Exception:
            self.cm = self.core.compile_model(model, 'CPU', {})
        self.device = device
        self.req = self.cm.create_infer_request()

    def infer(self, img):
        t0 = time.perf_counter()
        blob, r, dx, dy = letterbox(img, self.size)
        out = self.req.infer({0: blob})
        arr = np.asarray(list(out.values())[0])[0].T
        items = []
        for row in arr:
            s = float(row[4])
            if s < PERSON_CONF:
                continue
            x, y, w, h = [float(v) for v in row[:4]]
            kp = []
            if len(row) >= 5 + 51:
                for k in range(17):
                    kx, ky, kc = row[5 + k * 3:8 + k * 3]
                    kp.append([(float(kx) - dx) / r, (float(ky) - dy) / r, float(kc)])
            # ★ 框坐标必须先转成 Python float：numpy 标量会一路传到去重记录里
            #   （_box_h_px → trans/shape），落盘 json.dump 直接报 float32 不可序列化。
            items.append(([(x - w / 2 - dx) / r, (y - h / 2 - dy) / r,
                           (x + w / 2 - dx) / r, (y + h / 2 - dy) / r], s, kp))
        return nms(items), (time.perf_counter() - t0) * 1000


def to_640(img):
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def norm_box(b):
    return [round(float(b[0]) / W, 4), round(float(b[1]) / H, 4),
            round(float(b[2]) / W, 4), round(float(b[3]) / H, 4)]


class PoseStage:
    """一帧 → 每个变体的检测列表。

    用法：
        st = PoseStage(models_dir)            # 懒加载，第一次 infer 才编译模型
        st.set_court(court)                   # 场地标定（裁切区 / 涂灰 / 脚点过滤都靠它）
        for fr in frames:                     # fr 是原始分辨率彩色帧
            out = st.process(fr)              # ({变体: (people, drops, miss, call, ms2)}, ms1)

    `process` 内部与 `pose_exp.py` 的主循环逐行同口径：
      第一步（640）→ 每个框裁图（外扩 1.25）→ 第二步（320 / 256）各精修一次
      → 精修后重新做脚点过滤 → 骨架去重。
    """

    def __init__(self, models_dir, variants=None, device='GPU', vid_size=None):
        self.models_dir = models_dir
        self.variants = list(variants or VARIANTS)
        self.device = device
        # ★ 视频真实分辨率：裁图与坐标换算都要用它。原来写死 1920×1080，
        #   换一条 1280×720 的视频就会把框算到画面外。默认仍是 1920×1080。
        self.vid_w, self.vid_h = (int(vid_size[0]), int(vid_size[1])) if vid_size \
            else (VID_W, VID_H)
        self._models = {}
        self._det = (None, None, None)
        self._hground = None

    # ---- 模型：懒加载，扫描作业启动时不占时间 ----
    def model(self, size):
        m = self._models.get(size)
        if m is None:
            from pathlib import Path
            m = YoloPose(Path(self.models_dir) / MODEL_FILES[size], size, self.device)
            self._models[size] = m
        return m

    def set_court(self, court):
        """场地标定 → 检测裁切区 / 涂灰多边形 / 脚点过滤四边形 / 地面单应。"""
        import rally_stream as rs
        if court:
            self._hground = rs._ground_homography(court, W, H)
            self._det = rs._court_det_region(court, W, H)
        else:
            self._hground = None
            self._det = (None, None, None)

    @property
    def det(self):
        return self._det

    @property
    def hground(self):
        return self._hground

    # ---- 第一步：整帧 640 找人 ----
    def stage1(self, small):
        """small 是 640×360 彩色帧。返回 (base, ms)。base 里框/关键点都是 640×360 像素。"""
        det = self._det
        x0 = y0 = 0
        sub = small
        if det[0]:
            x0, y0, x1, y1 = [int(v) for v in det[0]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if x1 - x0 >= 32 and y1 - y0 >= 32:
                sub = small[y0:y1, x0:x1].copy()
            else:
                x0 = y0 = 0
        if det[1] is not None and len(det[1]) >= 3:
            m = np.zeros(sub.shape[:2], np.uint8)
            q = np.round(np.asarray(det[1], np.float32) -
                         np.float32([x0, y0])).astype(np.int32)
            cv2.fillPoly(m, [q], 255)
            sub[m == 0] = 114
        t1 = time.perf_counter()
        items, _ms = self.model(640).infer(sub)
        ms = (time.perf_counter() - t1) * 1000.0
        base = []
        # ★ 2026-12-09 用户拍板：去掉流水线那层交并比 0.45。
        #   实测（抽样 850 帧）：这层只删 4 个框，且第二步单独精修时都说「这块裁图里没有人」；
        #   而模型自带 NMS 0.5 删掉的 28604 个候选 100% 是重复候选 —— 那层绝不能去。
        for b, s, kp in items:
            wb = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
            kp = [[q[0] + x0, q[1] + y0, q[2]] for q in kp]
            if wb[3] < H * 0.28:
                continue
            fx, fy = foot_pt_est(wb, kp)
            if det[2] is not None and len(det[2]) >= 3:
                if cv2.pointPolygonTest(np.asarray(det[2], np.float32),
                                        (fx, fy), False) < 0:
                    continue
            base.append({'bbox': wb, 'score': s, 'kpts': kp})
        return base, ms

    # ---- 第二步：每个第一步框裁图精修 ----
    def _crop_of(self, fr, b):
        x0, y0, x1, y1 = b
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = max(x1 - x0, y1 - y0) * CROP_EXPAND
        sx = self.vid_w / W
        X, Y, S = cx * sx, cy * (self.vid_h / H), side * sx
        x0 = int(max(0, X - S / 2)); y0 = int(max(0, Y - S / 2))
        x1 = int(min(self.vid_w, X + S / 2)); y1 = int(min(self.vid_h, Y + S / 2))
        return fr[y0:y1, x0:x1], x0, y0, (x1 - x0)

    def second_yolo(self, model, fr, b):
        """一张裁图 → 一个精修结果。返回 (nb, kp, ms, win)。

        ★ 一张裁图只换回一个框：模型常给 2~5 个候选（裁图边长是框的 1.25 倍，
        几乎必然把旁边的人切进来一部分），这里按「分数 − 0.002×偏心」挑一个。
        偏心 = 候选框中心到裁图中心的曼哈顿距离（裁图像素）。
        """
        crop, x0, y0, cw = self._crop_of(fr, b)
        its, ms = model.infer(crop)
        win = [int(x0), int(y0), int(x0 + crop.shape[1]), int(y0 + crop.shape[0])]
        if not its:
            return None, None, ms, win
        best = max(its, key=lambda z: z[1] - 0.002 * (
            abs((z[0][0] + z[0][2]) / 2 - cw / 2) +
            abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
        sx, sy = self.vid_w / W, self.vid_h / H
        nb = [(best[0][0] + x0) / sx, (best[0][1] + y0) / sy,
              (best[0][2] + x0) / sx, (best[0][3] + y0) / sy]
        kp = [[(q[0] + x0) / self.vid_w, (q[1] + y0) / self.vid_h, q[2]] for q in best[2]]
        return nb, kp, ms, win

    def process(self, fr):
        """一帧（原始分辨率彩色）→ ({变体: (people, drops, second_miss, call, ms2)}, ms1)。

        people 的 bbox 是 640×360 像素、kpts 是归一化 0~1（与 pose_exp 落盘前一致）。
        call = 这一帧第二步**成功**精修的次数（裁图里没找到人的不算）；
        ms2  = 这一帧第二步纯推理耗时之和（不含裁图切片），ms1 = 第一步推理耗时。
        """
        small = to_640(fr)
        base, ms1 = self.stage1(small)
        out = {}
        if not base:
            for v in self.variants:
                out[v] = ([], [], [], 0, 0.0)
            return out, ms1

        for v in self.variants:
            people = [{'bbox': list(p['bbox']), 'score': p['score'],
                       'kpts': [[q[0] / W, q[1] / H, q[2]] for q in p['kpts']]}
                      for p in base]
            model = self.model(320 if v == 'ylp640_320' else 256)
            drops = []
            miss = []
            call = 0
            ms2 = 0.0
            refined = []
            for si, p in enumerate(people):
                nb, kp, _ms, win = self.second_yolo(model, fr, p['bbox'])
                ms2 += _ms
                if kp is None:
                    # ★ 第二步在第一步给出的裁图里一个人都没找到。
                    #   第一步的框只用来给第二步裁图定位、按设计这里必须有人；
                    #   以前这里静默 continue，等于让第一步的框和骨架活到最后（违反「第一步阅后即焚」）。
                    #   现在只记录、不沿用：这条框直接不进 refined，由调用方决定是代码坏了还是第一步误检。
                    miss.append({'src': si, 'src_bbox': norm_box(p['bbox']),
                                 'src_score': round(p['score'], 3), 'crop': win})
                    continue
                call += 1
                # ★ 落盘「这个精修框来自哪个第一步框」，方便 debug（第一步的框本身不参与输出）
                p['src'] = si
                p['src_bbox'] = norm_box(p['bbox'])
                p['src_score'] = round(p['score'], 3)
                p['crop'] = win
                if nb is not None:
                    p['bbox'] = nb
                p['kpts'] = kp
                refined.append(p)
            people = refined

            # 第二步精修后重新做脚点过滤：精修框可能漂到其他人/场外，
            # 不重新过滤会把 0:18.17 那种低分框的脚点甩到 y=24m。
            det = self._det
            if det[2] is not None and len(det[2]) >= 3:
                kept = []
                poly = np.asarray(det[2], np.float32)
                for p in people:
                    kp_px = [[q[0] * W, q[1] * H, q[2]] for q in p['kpts']]
                    fx, fy = foot_pt_est(p['bbox'], kp_px)
                    if cv2.pointPolygonTest(poly, (fx, fy), False) >= 0:
                        kept.append(p)
                    else:
                        drops.append({'src': p['src'], 'reason': 'foot_out',
                                      'bbox': norm_box(p['bbox']),
                                      'src_bbox': p['src_bbox']})
                people = kept

            # ★ 2026-12-09 用户拍板：第二步精修后的去重从「交并比 0.5」换成骨架判据。
            people, killed = dedup_skel(people)
            for k in killed:
                p, why = k[0], k[1]
                rec = {'src': p.get('src'), 'reason': why,
                       'bbox': norm_box(p['bbox']),
                       'src_bbox': p.get('src_bbox')}
                if len(k) >= 5:
                    rec.update({'trans': round(k[2], 3), 'shape': round(k[3], 3),
                                'shared': k[4]})
                drops.append(rec)
            out[v] = (people, drops, miss, call, ms2)
        return out, ms1


def row_of(people):
    """people → 落盘用的那一行（pose_exp_results.json 的 people[变体] 元素）。"""
    return [
        {'bbox': norm_box(p['bbox']), 'score': round(p['score'], 3),
         'src': p['src'], 'src_bbox': p['src_bbox'],
         'src_score': p['src_score'], 'crop': p['crop'],
         'kpts': [[round(q[0], 4), round(q[1], 4), round(q[2], 3)]
                  for q in p['kpts']]}
        for p in people
    ]
