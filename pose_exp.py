"""10s 五种人形姿态算法对比实验（OpenVINO GPU / CPU）。

第一步统一用 YOLOv8n-pose 640 出框（彩色、2.1m 长方体裁切 + 涂灰 + 脚点过滤 + 合并框）；第二步按变体做 320/256/MediaPipe 256。
输出 pose_exp_results.json 和 pose_exp_report.html。
"""
import cv2
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import openvino as ov

import rally_stream as rs
import app_server as A

ROOT = Path(__file__).resolve().parent
VIDEO = str(ROOT / 'annot.mp4')
T0, T1 = 0.0, 170.0
FPS = 30
W, H = 640, 360
VID_W, VID_H = 1920, 1080
PERSON_CONF = 0.12
FAR_H = 0.30 * H          # 单应失败时的兜底：框高小于 108px 视为远区
IOU_NMS = 0.5
CROP_EXPAND = 1.25        # 人体框外扩倍数；MMPose/常见 top-down 流程默认 1.25

VARIANTS = ['ylp640', 'ylp640_320', 'ylp640_256']
TITLES = {
    'ylp640': 'YLP640',
    'ylp640_half320': 'YLP640+0.5*YLP320',
    'ylp640_320': 'YLP640+YLP320',
    'ylp640_256': 'YLP640+YLP256',
    'ylp640_mpp256': 'YLP640+MPP256',
}


def load_court():
    try:
        u = 'http://127.0.0.1:8766/api/state?path=annot.mp4'
        return json.load(urllib.request.urlopen(u, timeout=5)).get('court')
    except Exception:
        return None


COURT = load_court()
HGROUND = rs._ground_homography(COURT, W, H) if COURT else None
DET = rs._court_det_region(COURT, W, H) if COURT else (None, None, None)


def is_far(b, kp=None):
    """远区：脚点（躯干中点在框底的投影）投到球场后半场；单应失败时退回框高阈值。

    kp 是归一化到 0~1 的 17 点，躯干中点取左右肩+左右髋中置信度 ≥0.2 的点的水平均值。
    """
    x = (b[0] + b[2]) / 2.0
    if kp:
        xs = [kp[i][0] * W for i in (5, 6, 11, 12)
              if i < len(kp) and kp[i][2] >= 0.2]
        if len(xs) >= 2:
            x = sum(xs) / len(xs)
    if HGROUND is not None:
        v = HGROUND @ np.array([x, b[3], 1.0])
        if abs(v[2]) > 1e-9:
            return (v[1] / v[2]) > (rs.GR_H / 2)
    return (b[3] - b[1]) < FAR_H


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


class YoloPose:
    def __init__(self, path, size, device='GPU'):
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
            x, y, w, h = row[:4]
            kp = []
            if len(row) >= 5 + 51:
                for k in range(17):
                    kx, ky, kc = row[5 + k * 3:8 + k * 3]
                    kp.append([(float(kx) - dx) / r, (float(ky) - dy) / r, float(kc)])
            items.append(([(x - w / 2 - dx) / r, (y - h / 2 - dy) / r,
                           (x + w / 2 - dx) / r, (y + h / 2 - dy) / r], s, kp))
        return nms(items), (time.perf_counter() - t0) * 1000


class MediaPipePose:
    def __init__(self, path):
        self.sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        self.name = self.sess.get_inputs()[0].name
        # COCO 17 <- BlazePose 33/39
        self.map = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]

    def infer(self, crop):
        t0 = time.perf_counter()
        inp = cv2.resize(crop, (256, 256)).astype(np.float32) / 255.0
        out = self.sess.run(None, {self.name: inp[None, ...]})
        lm = np.asarray(out[0]).reshape(39, 5)
        kp = []
        for idx in self.map:
            x, y, z, vis, pres = lm[idx]
            c = 1.0 / (1.0 + math.exp(-float(vis)))
            kp.append([float(x), float(y), min(1.0, max(0.0, c))])
        return kp, (time.perf_counter() - t0) * 1000


def stage1_reader(path, size=640):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, T0 * 1000.0)
    n = int(round((T1 - T0) * FPS))
    frames = []
    t0 = time.perf_counter()
    while len(frames) < n:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames, (time.perf_counter() - t0) * 1000 / max(1, len(frames))


def to_640(img):
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)


def norm_box(b):
    return [round(float(b[0]) / W, 4), round(float(b[1]) / H, 4),
            round(float(b[2]) / W, 4), round(float(b[3]) / H, 4)]


def main():
    frames, decode_ms = stage1_reader(VIDEO)
    print('frames', len(frames), 'decode ms/frame', round(decode_ms, 2))
    pose640 = YoloPose(ROOT / 'models/yolov8n-pose.onnx', 640, 'GPU')
    pose320 = YoloPose(ROOT / 'models/yolov8n-pose-320.onnx', 320, 'GPU')
    pose256 = YoloPose(ROOT / 'models/yolov8n-pose-256.onnx', 256, 'GPU')
    # MPP256 代码保留（MediaPipePose），但本轮不再计算。

    out_rows = {v: [] for v in VARIANTS}
    times = {v: [] for v in VARIANTS}
    stage1_ms = []
    far_shoulder = {v: [] for v in VARIANTS}
    far_hip = {v: [] for v in VARIANTS}
    second_calls = {v: 0 for v in VARIANTS}
    print('court', bool(COURT), 'det', DET[0], 'homography', HGROUND is not None)

    for fi, fr in enumerate(frames):
        t = T0 + fi / FPS
        small = to_640(fr)
        # 第一步与生产完全一致：彩色 + 长方体涂灰 + 脚点过滤 + 合并框
        x0 = y0 = 0
        sub = small
        if DET[0]:
            x0, y0, x1, y1 = [int(v) for v in DET[0]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            if x1 - x0 >= 32 and y1 - y0 >= 32:
                sub = small[y0:y1, x0:x1].copy()
            else:
                x0 = y0 = 0
        if DET[1] is not None and len(DET[1]) >= 3:
            m = np.zeros(sub.shape[:2], np.uint8)
            q = np.round(np.asarray(DET[1], np.float32) -
                         np.float32([x0, y0])).astype(np.int32)
            cv2.fillPoly(m, [q], 255)
            sub[m == 0] = 114
        t1 = time.perf_counter()
        items, ms1 = pose640.infer(sub)
        ms1 = (time.perf_counter() - t1) * 1000.0
        stage1_ms.append(ms1)
        base = []
        for b, s, kp in A._nms_people(items, 0.45):
            wb = [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
            kp = [[q[0] + x0, q[1] + y0, q[2]] for q in kp]
            if wb[3] < H * 0.28:
                continue
            fx = A._foot_x(wb, kp)
            if DET[2] is not None and len(DET[2]) >= 3:
                if cv2.pointPolygonTest(np.asarray(DET[2], np.float32),
                                        (fx, wb[3]), False) < 0:
                    continue
            base.append({'bbox': wb, 'score': s, 'kpts': kp})
        if not base:
            for v in VARIANTS:
                out_rows[v].append([round(t, 3), []])
                times[v].append(ms1)
            continue

        # 第二阶段的公共裁剪参数
        def crop_of(b):
            x0, y0, x1, y1 = b
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = max(x1 - x0, y1 - y0) * CROP_EXPAND
            sx = VID_W / W
            X, Y, S = cx * sx, cy * (VID_H / H), side * sx
            x0 = int(max(0, X - S / 2)); y0 = int(max(0, Y - S / 2))
            x1 = int(min(VID_W, X + S / 2)); y1 = int(min(VID_H, Y + S / 2))
            return fr[y0:y1, x0:x1], x0, y0, (x1 - x0)

        def second_yolo(model, b):
            crop, x0, y0, cw = crop_of(b)
            its, ms = model.infer(crop)
            if not its:
                return None, None, ms
            best = max(its, key=lambda z: z[1] - 0.002 * (
                abs((z[0][0] + z[0][2]) / 2 - cw / 2) +
                abs((z[0][1] + z[0][3]) / 2 - cw / 2)))
            sx, sy = VID_W / W, VID_H / H
            nb = [(best[0][0] + x0) / sx, (best[0][1] + y0) / sy,
                  (best[0][2] + x0) / sx, (best[0][3] + y0) / sy]
            kp = [[(q[0] + x0) / VID_W, (q[1] + y0) / VID_H, q[2]] for q in best[2]]
            return nb, kp, ms

        def second_mp(b):
            crop, x0, y0, cw = crop_of(b)
            kp, ms = mpp.infer(crop)
            kp = [[(q[0] / 256.0 * cw + x0) / VID_W,
                   (q[1] / 256.0 * cw + y0) / VID_H, q[2]] for q in kp]
            return kp, ms

        # 每个变体独立复制基础数据，互不影响
        for v in VARIANTS:
            people = [{'bbox': list(p['bbox']), 'score': p['score'],
                       'kpts': [[q[0] / W, q[1] / H, q[2]] for q in p['kpts']]}
                      for p in base]
            if v == 'ylp640':
                times[v].append(ms1)
            else:
                model = pose320 if v in ('ylp640_half320', 'ylp640_320') else pose256
                t2 = 0.0
                call = 0
                for p in people:
                    far = is_far(p['bbox'], p.get('kpts'))
                    if v == 'ylp640_half320' and not far:
                        continue
                    nb, kp, ms = second_yolo(model, p['bbox'])
                    t2 += ms
                    if kp is None:
                        continue
                    call += 1
                    # 第二步精修数据（框 + 关键点）存在时，直接取代第一步
                    if nb is not None:
                        p['bbox'] = nb
                    if v == 'ylp640_half320':
                        p['kpts'] = [[0.5 * a[0] + 0.5 * b[0],
                                      0.5 * a[1] + 0.5 * b[1],
                                      0.5 * a[2] + 0.5 * b[2]]
                                     for a, b in zip(p['kpts'], kp)]
                    else:
                        p['kpts'] = kp
                times[v].append(ms1 + t2)
                second_calls[v] += call

            # 第二步精修后重新做脚点过滤：精修框可能漂到其他人/场外，
            # 不重新过滤会把 0:18.17 那种低分框的脚点甩到 y=24m。
            if DET[2] is not None and len(DET[2]) >= 3:
                kept = []
                poly = np.asarray(DET[2], np.float32)
                for p in people:
                    kp_px = [[q[0] * W, q[1] * H, q[2]] for q in p['kpts']]
                    fx = A._foot_x(p['bbox'], kp_px)
                    if cv2.pointPolygonTest(poly, (fx, p['bbox'][3]), False) >= 0:
                        kept.append(p)
                people = kept

            # 第二步精修后的去重：各框来自不同裁剪，按社区建议做 NMS 0.5
            # （单帧不用包含度合并，避免前后遮挡的两个人被并成一个）
            items = [(p['bbox'], p['score'], p['kpts']) for p in people]
            people = [{'bbox': list(b), 'score': s, 'kpts': kp}
                      for b, s, kp in A._nms_people(items, 0.5)]

            out_rows[v].append([round(t, 3), [
                {'bbox': norm_box(p['bbox']), 'score': round(p['score'], 3),
                 'kpts': [[round(q[0], 4), round(q[1], 4), round(q[2], 3)]
                          for q in p['kpts']]}
                for p in people
            ]])

            # 固定看最右侧的远区人，避免指标在人之间跳
            cands = [p for p in people if is_far(p['bbox'], p.get('kpts'))]
            if cands:
                pf = max(cands, key=lambda p: (p['bbox'][0] + p['bbox'][2]) / 2)
                far_shoulder[v].append(abs(pf['kpts'][5][0] - pf['kpts'][6][0]) * W)
                far_hip[v].append(abs(pf['kpts'][11][0] - pf['kpts'][12][0]) * W)

        if fi % 30 == 0:
            print('t=%.1f' % t, 'stage1 %.1f ms' % ms1, flush=True)

    # 写 JSON（每个变体最终关键点）
    json_out = {
        'video': 'annot.mp4', 't0': T0, 't1': T1, 'fps': FPS,
        'variants': VARIANTS,
        'people': out_rows,
        'timing': {v: {'frames': len(times[v]), 'total_ms': float(sum(times[v])),
                       'mean_ms': float(np.mean(times[v])), 'second_calls': second_calls[v],
                       'second_avg': second_calls[v] / max(1, len(times[v]))} for v in VARIANTS},
        'stage1_ms': {'mean': float(np.mean(stage1_ms)), 'total': float(sum(stage1_ms))},
        'stability': {v: {'shoulder_mean': float(np.mean(far_shoulder[v])),
                          'shoulder_std': float(np.std(far_shoulder[v])),
                          'hip_mean': float(np.mean(far_hip[v])),
                          'hip_std': float(np.std(far_hip[v]))} for v in VARIANTS},
        'decode_ms_per_frame': decode_ms,
    }
    with open(ROOT / 'pose_exp_results.json', 'w', encoding='utf-8') as f:
        json.dump(json_out, f, ensure_ascii=False)
    print('json saved')

    # 报告
    rows = []
    decode_total = decode_ms * len(frames) / 1000.0
    stage1_total = json_out['stage1_ms']['total'] / 1000.0
    for v in VARIANTS:
        tt = json_out['timing'][v]
        st = json_out['stability'][v]
        inf_s = tt['total_ms'] / 1000.0
        e2e_s = inf_s + decode_total
        calls = max(1, tt['second_calls'])
        per_call = max(0.0, (tt['total_ms'] - json_out['stage1_ms']['total'])) / calls
        rows.append(f"<tr><td>{TITLES[v]}</td><td>{inf_s:.2f}</td>"
                    f"<td>{tt['mean_ms']:.1f}</td><td>{(T1-T0)/inf_s:.2f}x</td>"
                    f"<td>{e2e_s:.2f}</td><td>{(T1-T0)/e2e_s:.2f}x</td>"
                    f"<td>{tt['second_avg']:.2f}</td><td>{per_call:.1f}</td>"
                    f"<td>{st['shoulder_mean']:.2f} ± {st['shoulder_std']:.2f}</td>"
                    f"<td>{st['hip_mean']:.2f} ± {st['hip_std']:.2f}</td></tr>")
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8">
<title>人形姿态算法对比</title>
<style>
body{{font-family:system-ui,Segoe UI,Arial;margin:32px;background:#0f1115;color:#e6e6e6}}
h1{{font-size:22px}} table{{border-collapse:collapse;margin:16px 0;width:100%}}
th,td{{border:1px solid #333;padding:8px 10px;font-size:14px;text-align:right}}
th{{background:#1b1f27;color:#9fb3c8}} td:first-child,th:first-child{{text-align:left}}
.note{{color:#9aa4b2;font-size:13px;line-height:1.7}}
</style>
<h1>人形姿态算法 10s 对比</h1>
<p class="note">数据：annot.mp4 {T0:.0f}~{T1:.0f}s，{len(frames)} 帧。第一步统一 YOLOv8n-pose 640（彩色输入，OpenVINO GPU，与正式机标相同的 2.1m 长方体裁切 + 涂灰 + 脚点过滤 + 合并框，conf 0.12）；第二步人体框外扩 {CROP_EXPAND:g}×；远区 = 脚点投影到球场后半场，单应失败时退回框高 &lt; {FAR_H:.0f}px。解码 {decode_ms:.1f} ms/帧，共 {decode_total:.2f}s；第一步推理平均 {json_out['stage1_ms']['mean']:.1f} ms/帧，共 {stage1_total:.2f}s。</p>
<table><thead><tr><th>变体</th><th>推理总耗时(s)</th><th>推理ms/帧</th><th>推理实时</th><th>含解码总耗时(s)</th><th>含解码实时</th><th>二次人数/帧</th><th>二次人均ms</th><th>肩宽(px)</th><th>髋宽(px)</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="note">肩/髋宽取每帧最右侧的远区人，单位是 640×360 画面像素；标准差越小越稳。实时倍率 = 10s / 对应耗时。YOLO 320/256/640 走 OpenVINO GPU；MPP256 代码保留但本轮不计算。</p>
</body></html>"""
    (ROOT / 'pose_exp_report.html').write_text(html, encoding='utf-8')
    print('report saved')


if __name__ == '__main__':
    main()
