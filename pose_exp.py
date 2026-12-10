"""10s 五种人形姿态算法对比实验（OpenVINO GPU / CPU）。

第一步统一用 YOLOv8n-pose 640 出框（彩色、2.1m 长方体裁切 + 涂灰 + 脚点过滤 + 合并框）；第二步按变体做 320/256/MediaPipe 256。
输出 pose_exp_results.json 和 pose_exp_report.html。
"""
import cv2
import json
import math
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import openvino as ov

import rally_stream as rs
import app_server as A
import pose_stage as PS
import _t_paths as TP

ROOT = Path(__file__).resolve().parent
VIDEO = str(TP.VIDEO)
T0, T1 = 0.0, 170.0
FPS = 30

# ★ 2026-12-10：第二步的实现（模型封装 / 裁图 / 精修 / 骨架去重 / 脚点）已抽到
#   pose_stage.py，离线实验与生产机标扫描共用同一份，避免去重门槛与脚点口径分叉。
#   下面这些名字是「对外契约」：四十多个 _t_*.py 分析脚本按 P.xxx 调用，必须原样保留。
W, H = PS.W, PS.H
VID_W, VID_H = PS.VID_W, PS.VID_H
PERSON_CONF = PS.PERSON_CONF
IOU_NMS = PS.IOU_NMS
CROP_EXPAND = PS.CROP_EXPAND
VARIANTS = PS.VARIANTS
TITLES = PS.TITLES
DEDUP_CMIN = PS.DEDUP_CMIN
DEDUP_CONT = PS.DEDUP_CONT
DEDUP_TRANS = PS.DEDUP_TRANS
DEDUP_SHAPE = PS.DEDUP_SHAPE
NT_CONT = PS.NT_CONT
FOOT_TORSO_K = PS.FOOT_TORSO_K
letterbox = PS.letterbox
iou = PS.iou
nms = PS.nms
to_640 = PS.to_640
norm_box = PS.norm_box
YoloPose = PS.YoloPose
_torso = PS._torso
_box_h_px = PS._box_h_px
_skel_same = PS._skel_same
_dedup_skel = PS.dedup_skel
_foot_pt_est = PS.foot_pt_est

FAR_H = 0.30 * H          # 单应失败时的兜底：框高小于 108px 视为远区


def load_court():
    try:
        u = ('http://127.0.0.1:8766/api/state?path=' +
             urllib.parse.quote(os.path.abspath(VIDEO)))
        return json.load(urllib.request.urlopen(u, timeout=5)).get('court')
    except Exception:
        return None


COURT = load_court()
HGROUND = rs._ground_homography(COURT, W, H) if COURT else None
DET = rs._court_det_region(COURT, W, H) if COURT else (None, None, None)


def is_far(b, kp=None):
    """远区：脚点投到球场后半场；单应失败时退回框高阈值。

    脚点口径同 A._foot_point（《人形检测任务书》§27）。
    b 是整帧像素框；kp 是归一化到 0~1 的 17 点，先换成像素再用。
    """
    kp_px = [[q[0] * W, q[1] * H, q[2]] for q in kp] if kp else None
    x, y = A._foot_point(b, kp_px)
    if HGROUND is not None:
        v = HGROUND @ np.array([x, y, 1.0])
        if abs(v[2]) > 1e-9:
            return (v[1] / v[2]) > (rs.GR_H / 2)
    return (b[3] - b[1]) < FAR_H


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


def main():
    frames, decode_ms = stage1_reader(VIDEO)
    print('frames', len(frames), 'decode ms/frame', round(decode_ms, 2))
    # ★ 2026-12-10：第二步整条流水线已抽到 pose_stage.PoseStage（生产机标扫描共用同一份）。
    #   这里只负责「喂帧 + 记账」，算法一行都在 PoseStage 里。
    stage = PS.PoseStage(ROOT / 'models', VARIANTS, 'GPU')
    stage.set_court(COURT)

    out_rows = {v: [] for v in VARIANTS}
    drop_rows = {v: [] for v in VARIANTS}
    second_miss = []          # 第二步在第一步给的裁图里一个人都没找到的事件（跑完统一报错）
    times = {v: [] for v in VARIANTS}
    stage1_ms = []
    far_shoulder = {v: [] for v in VARIANTS}
    far_hip = {v: [] for v in VARIANTS}
    second_calls = {v: 0 for v in VARIANTS}
    print('court', bool(COURT), 'det', DET[0], 'homography', HGROUND is not None)

    for fi, fr in enumerate(frames):
        t = T0 + fi / FPS
        res, ms1 = stage.process(fr)
        stage1_ms.append(ms1)
        for v in VARIANTS:
            people, drops, miss, call, ms2 = res[v]
            for m in miss:
                second_miss.append({'t': round(t, 3), 'variant': v, **m})
            # 计时口径与抽取前一致：第一步推理 + 这一帧第二步纯推理（不含裁图切片）
            times[v].append(ms1 + ms2)
            # 第二步成功精修次数（裁图里没找到人的不算）
            second_calls[v] += call
            out_rows[v].append([round(t, 3), PS.row_of(people)])
            drop_rows[v].append([round(t, 3), drops])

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
        # ★ 落盘这次用的场地标定：检测裁切区 / 涂灰多边形 / 脚点过滤四边形都由它决定，
        #   标定一动整份数据就会变（2026-12-08 就因为左边线挪动，重跑结果与旧数据差 0.5% 的框）。
        'court': COURT,
        'det_region': [list(DET[0]) if DET[0] else None,
                       [[round(float(x), 4), round(float(y), 4)] for x, y in DET[1]] if DET[1] is not None else None,
                       [[round(float(x), 4), round(float(y), 4)] for x, y in DET[2]] if DET[2] is not None else None],
        'people': out_rows,
        # 被丢掉的人（每帧）：reason = foot_out（精修后脚点出界）/ skel（骨架判同一身体，
        # 重复框）/ no_torso_dup（躯干算不出，且与同帧某个框的包含度 ≥ 0.60）
        # src / src_bbox 指向它来自哪一个第一步框，方便回溯「这个人为什么没了」
        'dropped': drop_rows,
        # 第二步在第一步给的裁图里一个人都没找到的事件（正常应为空）
        'second_miss': second_miss,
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
    with open(TP.out('pose_exp_results.json'), 'w', encoding='utf-8') as f:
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
    TP.out('pose_exp_report.html').write_text(html, encoding='utf-8')
    print('report saved')

    # ★ 第二步漏检必须报错，不许静默：
    #   第一步（模糊图）说「这里有个人」，第二步（清晰图）却说「我没找到」——按设计不可能，
    #   真发生了要么是裁图窗口算错了，要么是第一步误检。数据已经落盘，这里只负责把事情喊出来。
    if second_miss:
        print('\n' + '!' * 72)
        print('第二步漏检 %d 次：第一步说这里有个人，第二步在裁图里一个人都没找到。'
              % len(second_miss))
        for m in second_miss[:20]:
            print('  %.2fs %s 第一步框#%d 分数 %.2f 裁图窗口 %s'
                  % (m['t'], m['variant'], m['src'], m['src_score'], m['crop']))
        if len(second_miss) > 20:
            print('  …… 其余 %d 条见 pose_exp_results.json 的 second_miss' % (len(second_miss) - 20))
        print('请判断：是代码有问题（裁图窗口算错），还是第一步误检。')
        print('!' * 72)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
