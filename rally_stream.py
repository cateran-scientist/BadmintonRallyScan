# -*- coding: utf-8 -*-
"""流式回合检测 v10

信号
----
* 近场运动量：只统计近处球场（y>=0.635）的帧差面积，排除远处球场的球员干扰
* 全场运动量：整块场地的帧差面积（近场球员跑到后场、身体被裁掉时作为补充）
* 音频：48 kHz、6 频带（最高 20 kHz），判据来自 audio48.py 的 balanced 档
  —— 高频够亮 + 30 ms 内掉得够快 + 不是孤立点，过滤脚步/人声/球鞋摩擦。

判据
----
1. 击球候选：audio48 的「6–20 kHz 起跳 + 低频不重 + 高频不拖长」。
   「机标击球（声音）」轨道直接发布这批复检通过的纯音频击球（不扣画面门控）。
1b. 球鞋摩擦剔除（只作用于声音轨）：鞋声是稳定的窄带谐波线，2–16 kHz 谱很尖、
   相对底噪的新增能量只覆盖少数几个 1/3 倍频程带。形态很窄、且 0.2–0.8 s 内
   没有任何「不窄」的独立候选作证的，判为鞋声丢掉。信号轨道（击球声强度）
   仍保留原始候选，方便回看。
2. 回合判断只用「融合击球」（hit_fusion：声音信心 + 画面信心 ≥ THR）这一路输入；
   不再单独用纯击球声或纯击球画峰，避免两路各自的误报/漏报直接决定回合。
3. 相邻融合击球间隔 > GAP 断链；GAP 由 hit_gap 的 hazard 曲线按当前检测率推出。
4. 边界：起点 = 首拍 - 0.25s，终点 = 末拍 + 0.90s（对齐人工标注的中位偏差）
5. 段内"近场静默 >= 2s 且只有 <=1 拍"处切一刀，防止两个回合被噪声击球连起来

两条输出不要混为一谈
--------------------
* `auto_hits`（时间轴「机标击球（声音）」）= 纯音频击球，只用于回看「听到了什么」，
  不参与回合判断；
* `auto`（机标回合）= 融合击球按上面的规则切出的回合。

检测顺序
--------
从播放位置检测到片尾后，自动回到 0 继续，直到回到起点为止（整片扫完一圈）。
"""
import math
import threading
import time

import cv2
import numpy as np

import audio48
import hit_fusion
import hit_gap
import gapfill

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
FPS = 30.0
W, H = 640, 360
LAG = 0.3
THR = 20
MINAREA = 20

# 2026-12-01 用户要求时间轴去掉「球落 / 球鞋 / 脚步」三条轨道，也不再计算这三类机标。
# 算法代码（audio48.detect_landings、_publish_aux、_publish 里的分类）全部保留，
# 把开关改回 True 即可恢复实时写入；False 时不计算、不写入，三条轨道保持为空。
AUX_TRACKS_ENABLED = False

# 近场：网后沿以下，排除远处球场的球员
POLY_NEAR = np.array([[0.150, 0.635], [0.950, 0.635], [0.980, 1.000], [0.120, 1.000]], np.float32)
# 全场：原来的范围，用于补足近场球员跑到后场时被裁掉的画面
POLY_ALL = np.array([[0.345, 0.500], [0.885, 0.500], [0.945, 1.000], [0.345, 1.000]], np.float32)

# ---- 音频前端：48 kHz + audio48 的 6 频带判据 ----
AUDIO_HZ = 48000
A_STEP = 4.0        # 每 4 秒音频做一次候选分析
A_PAD = 1.0         # 分析窗前后各留 1 秒：onset 要回看 250ms、衰减要往后看 500ms
A_COMMIT = 2.0      # balanced 判据要看「±2 秒内还有没有别的击球」，所以迟 2 秒才定稿
ADAPT_WIN = 120.0   # 高频门槛的自适应窗（秒）
ADAPT_PCT = 85.0    # 取窗内候选高频的 p85；在 annot 上等价于标定的 -7.5 dB
ADAPT_MIN = 20      # 窗内候选太少时退回标定值

# ---- 球鞋摩擦剔除（只作用于「机标击球（声音）」，信号轨仍保留原始候选） ----
# 球鞋摩擦是一条稳定的窄带谐波线：相对底噪的新增能量只落在少数几个
# 1/3 倍频程带上，2–16 kHz 谱也很尖；真击球是宽带冲激。
# 在 annot 0–175 s 上标定：四个鞋声（4.45/5.13/68.11/69.33）全部落在
# f2on<=0.009、f2pk<=0.003、cover<=5；真击球分布明显更高。
SHOE_F2_ON = 0.05    # 起跳帧 2–16 kHz 谱平坦度上限
SHOE_F2_PK = 0.05    # 峰值帧 2–16 kHz 谱平坦度上限
SHOE_COVER = 6       # 新增能量覆盖的 1/3 倍频程带上限
# 2026-12-01 按人标 0–40 s 球鞋声 / 0–170 s 击球声重新标定：
# 球鞋声在机标候选里的形态是「起跳帧谱很尖(flat2_on<0.09) + 谐波梳齿强(harm>=9)」。
# 这条组合在候选集上能清掉 6/6 个进机标的鞋声，只误杀 1/29 个真击球（156.06 s 轻挡）。
# 用户优先级：先提高可信度，可接受个别轻球被误杀。
SHOE_F2_ON_DEF = 0.10
# 2026-12-05 离线复核：0.09→0.10 只多清掉 2:33.96（f2on=0.094、harm=9.1，
# 距前后真击球 0.44/0.82 s 的多余点），0–170 s 检测率不变。
SHOE_HARM_DEF = 9.0
# 光看形态会误杀「轻挡/软球」：它们和鞋声一样窄、但总在别的击球附近。
# 所以 0.2–0.8 s 之内只要有一个「不窄」的独立候选，就认为是回合中的一拍，保留。
SHOE_GUARD = (0.20, 0.80)

# 谐波梳齿度（audio48.harmonicity）：鞋声是稳定的谐波线（1.2–5 kHz 基频 +
# 整数倍谐波），真击球是宽带冲激。实测 0–175 s：四个多余摩擦起音
# （8.33 / 53.10 / 92.70 / 101.06）谐波度 10.8–19.8 dB，而紧挨着的真击球
# （如 8.70 / 53.58 / 92.23 / 101.54）虽然也可能高，但 0.6 s 内存在一个
# 「强且明显不谐波」的候选作主击球 —— 那个才是这一拍的击球声。
HARM_THR = 10.0      # 判为谐波鞋声的梳齿度下限（dB）
HARM_COVER = 6       # 或：新增能量覆盖 <= 这么多带（窄带谐波线）
HARM_F2 = 0.06       # 或：峰值帧谱平坦度 <= 这个值（谱很尖）
HARM_WIT = 0.60      # 主击球作证窗（秒）
HARM_WIT_RISE = 20.0 # 作证候选的起跳强度下限
HARM_WIT_HARM = 8.0  # 作证候选的谐波度上限（明显不谐波）

STRENGTH = 1.40      # 击球强度门槛（audio48 的 _s 都在 8 以上，这条实际只作兜底）
NEAR_PEAK = 0.020    # 近场运动峰值（±0.5s；0.030 会杀掉远半场击球）
ALL_PEAK = 0.060     # 全场运动峰值（近场被裁掉时的补充）
NEAR_MIN = 0.018     # 补充通道仍要求的近场活动
# 断链间隔按人标 37 个回合的击球间隔分布标定（annot 全片）：
#   回合内相邻击球 p50=1.01 s、p95=2.53 s、p99=3.69 s、最大 4.64 s；
#   相邻两回合之间最近的击球间隔最小 8.17 s。
# 取 5.0 s：比回合内所有间隔都大（不切真回合），又远小于回合间的最小间隔。
GAP = 5.0
EDGE_SPAN = 1.6      # 链首尾吸收弱击球的时间范围
EDGE_PEAK = 0.010    # 边缘弱击球的近场峰值下限
PRE, POST = 0.25, 0.90
MIN_HITS = 1         # 允许 1 拍的回合（人标里有 12 个回合只有 0~1 拍可闻）
MIN_SPAN = 0.6
MERGE_GAP = 0.4      # 段间合并间隔（密集候选下 1.0 会把两个回合缝成一段）
VALLEY_LOW = 0.020   # 段内静默判定
VALLEY_RUN = 2.0
VALLEY_HITS = 1
VALLEY_MIN_SEG = 10.0  # 只有足够长的段才考虑切分（短段切开只会把回合切碎）
LIVE_GAP = 2.5       # 最近一拍多久之内算"比赛中"
OPEN_LAG = 1.2       # 末拍之后多久才认为这段结束（这之前只画虚线）
MAX_PULL = 3.2
PEAK_BIAS = 0.10     # 运动量窗口整体前移，补偿帧差与平滑的滞后

# ---- 「击球画」实时光流（沿用 scene_hit.py 的口径，改在扫描线程里逐帧算） ----
# 离线版：640x360 灰度缩到 320x180，整帧 Farneback，取远区(y 0.38~0.58)内
# 光流模长最大值，0.25 s 平滑，全片 p50/p99.5 归一化、p90 定峰。
# 实时版只有归一化口径不同：用最近 VH_WIN 秒的分位数（扫的时候拿不到全片）。
VH_FLOW_W, VH_FLOW_H = 320, 180
VH_SMOOTH = 0.25      # 平滑窗（挥拍持续约 0.3 s）
VH_PEAK_GAP = 0.45    # 两个峰的最小间隔（人标最短间隔 0.54 s）
VH_WIN = 120.0        # 归一化的滚动窗（秒）
VH_MIN_CTX = 8.0      # 至少扫出这么多秒的曲线才开始定峰
VH_SAVE = 8.0         # 击球画 / 频谱的落盘间隔（秒，墙上时间）
# 2026-12-04 用户反馈击球画帮助很小（远区检测带会混进邻场动作，近区动作又不在带内），
# 从界面与后台撤下：保留全部代码，把开关改回 True 即可恢复逐帧光流与画面峰。
VHIT_ENABLED = False

# ---- 「场地活动」俯视光流（扫描线程里和击球画共用一路解码） ----
# 把画面用球场单应 warp 到俯视长方形，在俯视平面上算 Farneback 位移场；
# group 不按「人」合并，而是按「运动实体」：相邻且在动、方向和大小相近的一小块
# （一条腿、一只手臂）就是一个 group；只有真正连在一起（<=4 格，约 0.2 m）
# 的碎块才合并，避免把两个人的动作粘成一组。
# 1 格约 5 cm：120 x 264 覆盖 6.1 m x 13.4 m。解码本身就是 640x360 / 10 fps，
# 所以位移单位是「俯视像素 / 帧（0.1 s）」。
GR_W, GR_H = 120, 264
GR_MIN_SPD = 2.0      # 低于此位移（约 10 cm/s）的箭头算噪声
GR_MIN_AREA = 24      # 连通域最小格数（约 0.06 m²）
GR_MAX_GROUPS = 16    # 每帧最多保留多少个 group（腿/臂级别，宁多勿粘）
GR_DIR_COS = 0.80     # 「方向和大小相近」：cos 下限（约 37°）
GR_SIZE_TOL = 0.55    # 平均速度相差不超过 55% 才算大小相近
GR_MERGE_DIST = 4     # 只有中心距 <= 4 格（约 0.2 m）的碎块才算同一运动实体
GR_SCORE_NORM = 20000.0  # 位移分归一化：sqrt(Σ(组内箭头大小之和)²) 的尺度（p90 约 14k）
GR_SAVE_HZ = 30       # group 位置/箭头的落盘频率（30 Hz = 每帧都有）
GR_PEOPLE_EVERY = 1   # 人形检测采样间隔（1 = 每帧都跑）
PEOPLE_ENABLED = False  # 人形检测：轨道/复选框已移除，默认不再计算；代码保留，需要时可改回 True
FLOW_ENABLED = False   # 「地面活动（位移）」：暂时关闭，节省机标算力（轨道保留，数据为空）

# ---- 「地面活动（帧差）」二值面积口径 ----
# 不关心帧差大小，只关心「两帧之间不同区域的面积」：
#   1) 每格 |Δ灰度| >= GR_DIFF_THR 记 1，否则记 0（滤掉噪声）；
#   2) 每格按它在俯视图上的球场区域加权（发球区 1.0、中场 0.6）；
#   3) 加权面积加总后平方，再归一化到 0~1。
GR_DIFF_THR = 16      # 48×96 灰度差噪声阈值（0~255）
GR_AREA_REF = 820.0   # 加权变化面积归一化尺度（annot 实测 p99≈630）：sd = (Σ权重 / REF)²
GR_DIFF_LAG = max(1, int(round(0.1 * FPS)))  # 帧差固定 0.1 s 基线：30 fps 时隔 3 帧比较
GR_RW, GR_RH = 48, 96  # 帧差比较网格（与服务端一致）



def _seg_intersect(a1, a2, b1, b2):
    """两条线段（按直线）求交，输入/输出都是图像像素坐标。"""
    x1, y1 = a1
    x2, y2 = a2
    x3, y3 = b1
    x4, y4 = b2
    d = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(d) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / d
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / d
    return (px, py)


def _ground_homography(court, iw, ih):
    """由标定线解出「图像 → 俯视场地」的单应（3x3）。

    输出画布 GR_W x GR_H 对应球场的宽 6.1 m / 长 13.4 m，y 小的一端是近底线。
    """
    if not court:
        return None
    by = {}
    for ln in (court.get('lines') or []):
        if isinstance(ln, dict) and ln.get('type') not in by:
            by[ln.get('type')] = ln
    L, R, N = by.get('left'), by.get('right'), by.get('net')
    NB, FB = by.get('near'), by.get('far')
    if not (L and R and N and NB and FB):
        return None

    def pt(p):
        return (float(p[0]) * iw, float(p[1]) * ih)

    def inter(a, b):
        try:
            return _seg_intersect(pt(a['p1']), pt(a['p2']), pt(b['p1']), pt(b['p2']))
        except Exception:
            return None

    nBL, nBR = inter(NB, L), inter(NB, R)
    fBL, fBR = inter(FB, L), inter(FB, R)
    if None in (nBL, nBR, fBL, fBR):
        return None
    src = np.float32([nBL, nBR, fBR, fBL])
    dst = np.float32([[0, 0], [GR_W, 0], [GR_W, GR_H], [0, GR_H]])
    return cv2.getPerspectiveTransform(src, dst)


COURT_W_M = 6.1
COURT_L_M = 13.4
PERSON_BOX_H = 2.1       # 人形检测长方体高度（m）
BASELINE_EXPAND_M = 1.0  # 底线外扩（m）；允许球员暂时到场外击球，边线不外扩


def _apply_h(H, x, y):
    v = H @ np.array([x, y, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def _project_p(P, x, y, z):
    v = P @ np.array([x, y, z, 1.0])
    if abs(v[2]) < 1e-9:
        return None
    return (float(v[0] / v[2]), float(v[1] / v[2]))


def _camera_from_planes(Hg, Hn):
    """由地面单应 + 网面单应解出 3×4 相机投影矩阵（米 → 像素）。"""
    g1, g2, g3 = Hg[:, 0], Hg[:, 1], Hg[:, 2]
    n1, n2, n3 = Hn[:, 0], Hn[:, 1], Hn[:, 2]
    target = 6.70 * g2 + g3          # 球网中线与地面的交点
    den = float(n1 @ n1 + n3 @ n3)
    if abs(den) < 1e-12:
        return None
    s = float((n1 @ g1 + n3 @ target) / den)
    p3 = s * n2
    return np.column_stack([g1, g2, p3, g3])


def _court_det_region(court, iw, ih, height=PERSON_BOX_H, baseline_expand=BASELINE_EXPAND_M):
    """球场 2.1 m 高长方体在画面上的检测区域。

    返回 (bbox, hull, ground)：
      bbox   = (x0, y0, x1, y1) 外接框，用于裁切；
      hull   = 长方体 8 个投影点的凸包（像素），用于把框外像素涂灰；
      ground = 地面场地四边形 (nBL, nBR, fBR, fBL)（像素），用于脚点过滤。
    底线（近/远）向外扩 baseline_expand 米，边线不扩；这样球员可以
    暂时退到底线外击球，但不会被边线外的观众/教练混进来。
    优先用地面单应 + 网面单应恢复真实相机投影；网带/立柱不全时用
    地面单应 + 网带像素高度兜底。失败返回 None（调用方退回整帧）。
    """
    if not court:
        return None
    by = {}
    for ln in (court.get('lines') or []):
        if isinstance(ln, dict) and ln.get('type') not in by:
            by[ln.get('type')] = ln
    L, R, N, NB, FB = (by.get('left'), by.get('right'), by.get('net'),
                       by.get('near'), by.get('far'))
    if not (L and R and N and NB and FB):
        return None

    def ptln(ln):
        return ((float(ln['p1'][0]) * iw, float(ln['p1'][1]) * ih),
                (float(ln['p2'][0]) * iw, float(ln['p2'][1]) * ih))

    def inter(a, b):
        pa, qa = ptln(a)
        pb, qb = ptln(b)
        try:
            return _seg_intersect(pa, qa, pb, qb)
        except Exception:
            return None

    nBL, nBR = inter(NB, L), inter(NB, R)
    fBL, fBR = inter(FB, L), inter(FB, R)
    if None in (nBL, nBR, fBL, fBR):
        return None
    Hg = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [COURT_W_M, 0], [COURT_W_M, COURT_L_M], [0, COURT_L_M]]),
        np.float32([nBL, nBR, fBR, fBL]))
    e = max(0.0, float(baseline_expand))
    base = [(0.0, -e), (COURT_W_M, -e),
            (COURT_W_M, COURT_L_M + e), (0.0, COURT_L_M + e)]
    P = None
    B, LP, RP = by.get('net_band'), by.get('post_l'), by.get('post_r')
    if B and LP and RP:
        bl, br = inter(N, LP), inter(N, RP)
        tr, tl = inter(B, RP), inter(B, LP)
        if None not in (bl, br, tr, tl):
            Hn = cv2.getPerspectiveTransform(
                np.float32([[0, 0], [COURT_W_M, 0],
                            [COURT_W_M, 1.55], [0, 1.55]]),
                np.float32([bl, br, tr, tl]))
            P = _camera_from_planes(Hg, Hn)
    pts = []
    if P is not None:
        for x, y in base:
            for z in (0.0, height):
                q = _project_p(P, x, y, z)
                if q is None:
                    return None
                pts.append(q)
    else:
        gpts = [_apply_h(Hg, x, y) for x, y in base]
        if any(q is None for q in gpts):
            return None
        try:
            na = ptln(N)
            ba = ptln(B)
            net_px = math.hypot((ba[0][0] + ba[1][0] - na[0][0] - na[1][0]) / 2,
                                (ba[0][1] + ba[1][1] - na[0][1] - na[1][1]) / 2)
        except Exception:
            net_px = 0.0
        if net_px <= 1:
            net_px = ih * 0.18
        vac = net_px / 1.55
        c0 = _apply_h(Hg, COURT_W_M / 2, COURT_L_M / 2)
        c1 = _apply_h(Hg, COURT_W_M / 2, COURT_L_M / 2 + 0.5)
        nsy = (math.hypot(c1[0] - c0[0], c1[1] - c0[1]) / 0.5
               if (c0 and c1) else 1.0)
        for (x, y), (gx, gy) in zip(base, gpts):
            p0 = _apply_h(Hg, x, y)
            p1 = _apply_h(Hg, x, y + 0.5)
            sy = (math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.5
                  if (p0 and p1) else nsy)
            vert = vac * (sy / max(nsy, 1e-6))
            pts.append((gx, gy))
            pts.append((gx, gy - height * vert))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = 6.0
    x0 = max(0.0, min(xs) - pad)
    y0 = max(0.0, min(ys) - pad)
    x1 = min(float(iw), max(xs) + pad)
    y1 = min(float(ih), max(ys) + pad)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    bbox = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
    hull = cv2.convexHull(np.float32(pts)).reshape(-1, 2)
    ground = np.float32([nBL, nBR, fBR, fBL])
    return bbox, hull, ground


def _court_crop(court, iw, ih, height=PERSON_BOX_H):
    """兼容旧调用：只返回 2.1 m 长方体投影的外接框。"""
    r = _court_det_region(court, iw, ih, height)
    return r[0] if r else None


def _ground_pos_weights(H=None):
    """俯视 48×96 网格的「位置权重」：按球场区域给权重，和原画面像素无关。

    前发球线距网约 1.98 m（场地长 13.4 m），从底线算约 4.72 m → 归一化 0.35。
    两个发球区（含接发球站位）权重 1.0；中场 0.6，边界做 0.67 m 的平滑过渡。
    """
    y = (np.arange(GR_RH) + 0.5) / GR_RH
    edge = 0.352
    soft = 0.05
    near = np.clip((edge - y) / soft + 0.5, 0.0, 1.0)
    far = np.clip((y - (1.0 - edge)) / soft + 0.5, 0.0, 1.0)
    w = 0.60 + 0.40 * np.maximum(near, far)
    return np.repeat(w[:, None], GR_RW, axis=1).astype(np.float32)


def _ground_groups(fl):
    """把俯视光流场聚成 group（一个 group = 一个运动实体，如一条腿/一只手臂）。

    先按位移阈值做连通域；只把「几乎贴在一起（<= GR_MERGE_DIST）、方向相近、
    大小相近」的碎块合并成同一个运动实体，不再按「一个人」跨肢体合并。
    每组返回 [contour, cx, cy, dx, dy, score, area]：
      - contour 是俯视像素坐标的真轮廓（approxPolyDP 简化，<=24 点）；
      - 中心/位移用俯视像素坐标；
      - score = (组内所有箭头大小之和)²，作为这一组的活动分。
    """
    vx = fl[..., 0]
    vy = fl[..., 1]
    spd = np.sqrt(vx * vx + vy * vy)
    mask = (spd >= GR_MIN_SPD).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    parts = []
    for k in range(1, n):
        area = int(st[k, cv2.CC_STAT_AREA])
        if area < GR_MIN_AREA:
            continue
        sel = (lab == k)
        dx = float(vx[sel].mean())
        dy = float(vy[sel].mean())
        m = math.hypot(dx, dy)
        if m < GR_MIN_SPD:
            continue
        # 组内方向必须大体一致，否则这是两种相反的运动被连在一起了
        cosang = (vx[sel] * dx + vy[sel] * dy) / np.maximum(1e-6, spd[sel] * m)
        if float(cosang.mean()) < GR_DIR_COS:
            continue
        ys, xs = np.nonzero(sel)
        parts.append({'k': k,
                      'x0': float(xs.min()), 'y0': float(ys.min()),
                      'x1': float(xs.max()), 'y1': float(ys.max()),
                      'cx': float(xs.mean()), 'cy': float(ys.mean()),
                      'dx': dx, 'dy': dy, 'm': m,
                      'area': float(area), 'sum': float(spd[sel].sum())})
    if not parts:
        return []
    # 并查集：相邻 + 方向相近 + 大小相近的块合成一个 group
    par = list(range(len(parts)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            a, b = parts[i], parts[j]
            if math.hypot(a['cx'] - b['cx'], a['cy'] - b['cy']) > GR_MERGE_DIST:
                continue
            ma, mb = a['m'], b['m']
            if abs(ma - mb) > GR_SIZE_TOL * max(ma, mb):
                continue
            ca = (a['dx'] * b['dx'] + a['dy'] * b['dy']) / max(1e-6, ma * mb)
            if ca < GR_DIR_COS:
                continue
            par[find(i)] = find(j)
    buckets = {}
    for i, p in enumerate(parts):
        buckets.setdefault(find(i), []).append(p)
    out = []
    for ps in buckets.values():
        area = sum(p['area'] for p in ps)
        cx = sum(p['cx'] * p['area'] for p in ps) / area
        cy = sum(p['cy'] * p['area'] for p in ps) / area
        dx = sum(p['dx'] * p['area'] for p in ps) / area
        dy = sum(p['dy'] * p['area'] for p in ps) / area
        ssum = sum(p['sum'] for p in ps)
        # 真正的 group 轮廓：这一组所有连通域的并集，取最大外轮廓并简化
        m = np.isin(lab, [p['k'] for p in ps]).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        ap = cv2.approxPolyDP(c, 1.8, True).reshape(-1, 2)
        if len(ap) > 24:
            ap = ap[::max(1, len(ap) // 24)]
        contour = [[int(x), int(y)] for x, y in ap]
        out.append([contour, cx, cy, dx, dy, ssum * ssum, area])
    out.sort(key=lambda g: -g[5])
    return out[:GR_MAX_GROUPS]


def _narrow_impact(e):
    """鞋声的形态：2–16 kHz 谱很尖（能量只在几个谐波上）+ 新增能量覆盖的
    1/3 倍频程带很少。真击球是宽带冲激，这两项都明显更高。"""
    return (e.get('flat2_on', 1.0) < SHOE_F2_ON
            and e.get('flat2_pk', 1.0) < SHOE_F2_PK
            and e.get('cover2', 99.0) <= SHOE_COVER
            and float(e.get('hf') or -99.0) >= -20.0)   # 高频太暗的是说话声，不是鞋声


def _harmonic_impact(e):
    """谐波鞋声的形态：谱是稳定的谐波梳齿，且新增能量不铺满宽带。"""
    return (e.get('harm', 0.0) >= HARM_THR
            and (e.get('cover2', 99.0) <= HARM_COVER
                 or e.get('flat2_pk', 1.0) <= HARM_F2))


def _definite_shoe(e):
    """高置信球鞋声：起跳帧谱很尖 + 谐波梳齿强。

    用人标 0–40 s 球鞋声和 0–170 s 击球声标定。和 _narrow_impact 不同，
    这条**不要求** 0.2–0.8 s 内有“不窄候选”作证 —— 恰好在回合中、紧挨着
    真击球的那次鞋声，正是机标击球里最主要的误报来源，不能再靠作证放行。
    2026-12-01 复核 0–120 s：把 harm 门槛从 9 放宽到 5.5（同时 flat2_on 收紧到
    0.05）后，69.33/80.78/90.04/99.71 四个鞋声误报才被覆盖；原 <0.09 & >=9 保留作并集。
    """
    f = e.get('flat2_on', 1.0)
    h = e.get('harm', 0.0)
    # 2026-12-05 离线复核：第二档 5.5→5.2，只多清掉 2:39.87（窄带、弱、拖 220 ms，
    # 用户未标为击球），检测率不变；4.8 会误杀 0:42.69 的真击球，所以停在 5.2。
    return ((f < SHOE_F2_ON_DEF and h >= SHOE_HARM_DEF)
            or (f < 0.05 and h >= 5.2))


def _landing_sound(e):
    """球落声：低频相对高频很突出、且低频衰减很快（与击球的 200–300 ms 拖尾不同）。"""
    return (e.get('lf6', -99.0) >= 14.5
            and e.get('d_low', 999.0) <= 100.0)


def _speech_like(e):
    """说话声：高频很暗；或各频带都很低且低频没有起跳（中频“咔”声）。"""
    bb = e.get('b') or (0.0,) * 6
    return (e.get('hf', -99.0) <= -12.0
            or (float(max(bb)) <= 6.0 and e.get('rlow', 0.0) <= 0.0))


def _soft_impact(e):
    """被鞋声形态误判的「轻击 / 沉闷击球」。

    两类：
    * mid：中频起跳（rMID>=6），高频衰减够快（tail30<=-8），但不是极短的一记
      （d_hf>=80）。0:08.86 这种轻的中频击球此前被 _definite_shoe 误杀；
      而已知鞋声（4.45/5.13/68.11/53.10/101.06）d_hf 都在 32–61，不会豁免。
    * low：低频起跳（rlow>=8），低频在 30 ms 内回落（tail_low<=-2），且不是
      纯轰鸣（lf6<=20）。1:43.71 这种沉闷击球此前被 _definite_shoe 误杀。
    """
    src = e.get('src')
    if src == 'mid':
        return e.get('tail30', 0.0) <= -8.0 and e.get('d_hf', 0.0) >= 80.0
    if src == 'low':
        return (e.get('rlow', 0.0) >= 8.0 and e.get('lf6', 99.0) <= 20.0
                and e.get('tail_low', 0.0) <= -2.0)
    return False


def _soft_witness(h, ev, times):
    """软冲击要有「回合中段」作证：±2 s 内存在一个强且正常的击球候选。

    这样 1:43.71（附近有 1:44.98）、0:08.86（附近有 0:09.66）能保留；
    2:19.96 这种孤立在发球/死球区、周围只有鞋声的软冲击会被清掉。
    """
    lo = int(np.searchsorted(times, h['t'] - 2.0))
    hi = int(np.searchsorted(times, h['t'] + 2.0, side='right'))
    for q in ev[lo:hi]:
        if abs(q['t'] - h['t']) < 0.05:
            continue
        if (q.get('rise', 0.0) >= 18.0 and not _definite_shoe(q)
                and not _soft_impact(q) and not _narrow_impact(q)):
            return True
    return False


def _nms_block(e):
    """NMS 时不参加「抢位」的候选：高置信球鞋声。

    它们一定会被 drop_shoe_hits 删掉，却常在 0.15–0.25 s 内挤掉真正的击球
    （1:30.63 vs 1:30.81、2:45.25 vs 2:45.52）。n_near 仍按全量候选算，
    见 audio48.detect_hits(block=...)。

    不把「说话声 / 球落」放进来：说话声里可能藏着轻击球，要留给
    drop_shoe_hits 的软球条款判断，提前从 NMS 里拿掉就再也救不回来了。
    """
    return _definite_shoe(e) and not _soft_impact(e)


def drop_shoe_hits(hits, ev, times):
    """从「机标击球（声音）」里剔除球鞋摩擦声。

    hits 是 audio48.detect_hits 在本 pass 上的输出；ev/times 是同一 pass 的全部候选。
    两步：
    1. 形态很窄的候选（2–16 kHz 很尖 + 新增能量只覆盖几个 1/3 倍频程带），
       如果 0.2–0.8 s 内找不到任何「不窄」的独立候选作证，就当鞋声丢掉。
    2. 谐波梳齿点：如果 0.6 s 内存在一个「强且明显不谐波」的候选（那是这一拍真正
       的击球），就把这个谐波点当作同一次摩擦的余音丢掉。只有谐波、旁边又没有
       主击球作证的保留 —— 轻挡/软球也可能短暂谐波，不能只凭谐波就删。
    """
    out = []
    for h in hits:
        # 高置信鞋声 / 球落声：直接剔除（不看作证）。这是提高机标可信度的主要一刀。
        # 但中频轻击 / 低频沉闷击球形态上也像鞋声，先让 _soft_impact 豁免；
        # 豁免还要求 ±2 s 内有正常击球作证，避免死球区的软冲击混进来。
        if _definite_shoe(h) and not (_soft_impact(h) and _soft_witness(h, ev, times)):
            continue
        if _landing_sound(h):
            continue
        # 说话声：绝大多数直接删；但轻击球也会落进这条（各频带都不高、低频没起跳），
        # 只要冲击形态还在（起跳够强、高频不暗、30 ms 掉得快）就保留。
        if _speech_like(h):
            soft = (h.get('rise', 0.0) >= 18.0 and h.get('hf', -99.0) >= -2.0
                    and h.get('tail30', 0.0) <= -5.0)
            if not soft:
                continue
        if _narrow_impact(h):
            lo = int(np.searchsorted(times, h['t'] - SHOE_GUARD[1]))
            hi = int(np.searchsorted(times, h['t'] + SHOE_GUARD[1], side='right'))
            witness = any(abs(q['t'] - h['t']) >= SHOE_GUARD[0] and not _narrow_impact(q)
                          for q in ev[lo:hi])
            if not witness:
                continue
        if _harmonic_impact(h):
            lo = int(np.searchsorted(times, h['t'] - HARM_WIT))
            hi = int(np.searchsorted(times, h['t'] + HARM_WIT, side='right'))
            witnessed = any(abs(q['t'] - h['t']) >= SHOE_GUARD[0]
                            and q.get('rise', 0.0) >= HARM_WIT_RISE
                            and q.get('harm', 0.0) < HARM_WIT_HARM
                            and not _narrow_impact(q)
                            for q in ev[lo:hi])
            if witnessed:
                continue
        out.append(h)
    # 回合结束后 / 孤立的低频冲击更像球落或杂音，不像击球。
    # 例：2:21.63 在 dead(2:21.06) 之后，±2 s 内没有任何别的机标点，
    # lf6=16.1（低频为主）、hf=-7.8（很暗）。只对最终保留点做孤立判断，
    # 所以回合中段的沉闷击球（如 1:43.77，前后都有击球）不会被误删。
    if not out:
        return out
    ts = np.array([h['t'] for h in out], float)
    kept = []
    for h in out:
        n = int((np.abs(ts - h['t']) <= 2.0).sum()) - 1
        if n == 0 and h.get('lf6', -99.0) >= 14.0 and h.get('hf', 0.0) <= -3.0:
            continue
        kept.append(h)
    return kept


class DetectJob(threading.Thread):
    def __init__(self, path, start, end, segments=None, duration=0.0):
        super().__init__(daemon=True)
        self.path = path
        # 「击球画」：逐帧光流在扫描里实时算（_recompute_vhit）。
        # 画面信心从这条实时曲线来，不再读 scene_hit.py 的离线缓存。
        self._vconf = []           # [(t, 画面信心)]，融合用
        self.vflow = {}            # pass -> [(t, 远区光流最大值)]
        self._vsc = {}             # pass -> [[t, 0~1]] 已算出的曲线（只追加）
        self._vscored = {}         # pass -> 已经算过多少帧
        self._vev = {}             # pass -> [[t, 峰分]] 因果检出的峰点
        self._vpeak = {}           # pass -> 正在等待确认的峰
        self._vcurve = []          # 所有 pass 合并、按时间排序的曲线
        self._vevents = []         # 所有 pass 合并的画面峰
        self._vpub = {}            # pass -> 已下发给前端的曲线条数
        self._vspec_rev = 0        # 频谱图版本号（前端靠它判断要不要重载）
        self._spec_cols = {}       # 列号 -> float32[80]（dB，行 0 = 16 kHz）
        self._spec_dur = float(duration or 0.0)
        self._v_saved = 0.0        # 上次落盘（墙上时间）
        self._vprev = None         # 上一帧缩放后的灰度（当前 pass）
        # 「场地活动」：俯视平面的光流 + 人（group）聚类
        self.gflow = {}            # pass -> [[t, 活动分, groups, sdiff, people]]
        self._gpub = {}            # pass -> 已下发给前端的行数（实时增量）
        self._gprev = None         # 上一帧俯视灰度（当前 pass）
        self._gprev48 = None       # 上一帧俯视 48×96 灰度（发球检测用）
        self._gH = None            # 图像 → 俯视 单应（3x3），首次解码时解出
        self._gW = None            # 48×96 每格的位置权重（面积占比）
        self._g_save_n = -1        # 已记录到第几个 GR_SAVE_HZ 时隙
        # 上一次（别的区间）已经算好的画面峰：本作业只扫缺口，这些区间不重算，
        # 但前端要一直显示着，所以一并下发（本作业扫到的区间用实时结果覆盖）。
        try:
            self._vbase = [e for e in (hit_fusion.load_vhit(path).get('events') or [])
                           if len(e) >= 2]
        except Exception:
            self._vbase = []
        self.t0 = max(0.0, start)
        self.t1 = end
        # segments 非空 = 「按缺口补扫」模式：作业只扫这几段，不再自动回片头补扫。
        # 传空 = 老行为（先扫 [起点, 片尾]，再回到 0 扫到起点）。
        segs = []
        for it in (segments or []):
            try:
                a = max(0.0, float(it[0]))
                b = float(it[1])
            except (TypeError, ValueError, IndexError):
                continue
            if b - a > 0.25:
                segs.append((a, b))
        # 注意：不要排序！调用方给的顺序是有意义的 ——
        # 缺口调度要「先扫播放头右边，再回头扫左边」，排序会把顺序打乱。
        if segs:
            self.passes = segs
            self.t0 = segs[0][0]
            self.t1 = segs[-1][1]
        else:
            # 先扫 [起点, 片尾]，再回到 0 扫到起点
            self.passes = [(self.t0, self.t1)]
            if self.t0 > 2.0:
                self.passes.append((0.0, self.t0))
        self.total = max(1e-3, sum(b - a for a, b in self.passes))

        self.pause = False
        self.stopped = False
        self.error = None
        # 置位表示「这个作业正在被换掉」：作业已经收尾退出，但对外仍要报 running，
        # 否则前端会以为检测结束、停掉轮询，新作业起来后就没人接收增量了。
        self.retargeting = False
        self.procs = []
        self.vpass = 0
        self.apass = 0
        self.pass_start = self.passes[0][0]
        self.pass_end = self.passes[0][1]
        self.video_t = self.t0
        self.done_video = False
        self.done_audio = False

        # 48 kHz 音频：候选按 pass 分开存，t 一律是绝对时间
        self.ev48 = {}             # pass -> [候选 dict（audio48.candidates 的输出）]
        self.ev_t_by_pass = {}     # pass -> 候选已经算到哪（绝对时间，比读取位置落后约 5s）
        self.h48 = {}              # pass -> {'decided': 已判定到哪, 'hits': [(t, score)]}
        self.audio_t_by_pass = {}  # pass -> 这一遍音频已经读到哪（绝对时间）
        self.audio_pass_done = set()  # 已完成音频收尾（含不足 4 秒的尾巴）的 pass
        self._audio_hits = []      # 本轮「门控前」的纯音频击球，写进 auto_hits
        self.raw = []             # 当前视频 pass 的 (t, near, all)
        self.motion = []          # (t, near_smoothed)
        self.motion_all = []      # (t, all_smoothed)
        self._mt = np.zeros(0)
        self._mn = np.zeros(0)
        self._ma = np.zeros(0)
        self._raw_n = -1
        self.segments = []
        self.gap = GAP           # 断链间隔（可由 hazard 的检测率参数热更新）
        self.display_motion = []
        self.display_hits = []
        self._disp_mot = []          # 按解码顺序的平滑运动量
        self._disp_shown = 0         # 已经转成 display_motion 的点数
        self.cov = []                # 画面运动量已扫过的区间 [(a, b), ...]
        self.cov_hits = []           # 声音击球已分析完的区间（音频比画面慢）
        self._valid = []          # 通过门控的强击球点
        self._last_seg = None
        self.in_rally = False
        self.live = None
        self._m_lock = threading.RLock()
        self._a_lock = threading.RLock()
        self._finished = False

    # ---------- 解码 ----------
    def _video_reader(self):
        fsz = W * H
        # 「场地活动」需要的单应：图像 → 俯视场地（标定来自 app_state 的 court）
        # 注意：CURRENT 只记当前视频路径，court 存在每个视频自己的 state 里，
        # 所以必须按 path 去 get_state 取；只读 CURRENT['court'] 会永远是 None。
        try:
            import app_server
            # 场地标定属于每个视频自己的状态：多视频同时机标时必须按 path 取，
            # 不能读「最后打开的那个视频」。
            court = (app_server.get_state(self.path) or {}).get('court')
            self._gH = _ground_homography(court, W, H)
            self._gW = _ground_pos_weights(self._gH)
            # 人形检测只在这块裁切里跑：球场 2.1 m 高长方体的画面投影外接框；
            # poly 是同一长方体的投影多边形，ground 是地面场地四边形
            det = _court_det_region(court, W, H) if court else None
            self._det_crop = det[0] if det else None
            self._det_poly = det[1] if det else None
            self._det_ground = det[2] if det else None
        except Exception:
            self._gH = None
            self._gW = None
            self._det_crop = None
            self._det_poly = None
            self._det_ground = None
        masks = {}
        areas = {}
        for name, poly in (('near', POLY_NEAR), ('all', POLY_ALL)):
            m = np.zeros((H, W), np.uint8)
            px = np.round(poly * np.array([W, H])).astype(np.int32)
            cv2.fillPoly(m, [px], 255)
            masks[name] = m
            areas[name] = float((m > 0).sum())
        lag = int(round(LAG * FPS))
        # 「击球画」远区掩膜（与 scene_hit.py 一致：y 0.38~0.58 的远端球员上半身）
        vy, vx = np.mgrid[0:VH_FLOW_H, 0:VH_FLOW_W]
        vhit_mask = ((vy / VH_FLOW_H > 0.38) & (vy / VH_FLOW_H < 0.58)
                     & (vx / VH_FLOW_W > 0.02) & (vx / VH_FLOW_W < 0.98))
        for pi, (a, b) in enumerate(self.passes):
            if self.stopped:
                break
            with self._m_lock:
                self.vpass = pi
                self.pass_start, self.pass_end = a, b
                self.raw = []
                self.motion = []
                self.motion_all = []
                self._mt = np.zeros(0)
                self._mn = np.zeros(0)
                self._ma = np.zeros(0)
                self._raw_n = -1
                self.video_t = a
                self._vprev = None
                self._gprev = None
                self._gprev48 = None
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a,
                   '-t', '%.3f' % max(0.1, b - a), '-i', self.path,
                   '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H),
                   '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
            p = subprocess_popen(cmd)
            self.procs.append(p)
            buf, means = [], []
            i = 0
            try:
                while not self.stopped:
                    if self.pause:
                        time.sleep(0.1)
                        continue
                    raw = p.stdout.read(fsz * 3)
                    if len(raw) < fsz * 3:
                        break
                    color = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                    fr = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
                    mi = float(fr.mean())
                    means.append(mi)
                    if len(means) > 300:
                        means.pop(0)
                    buf.append((fr.copy(), mi))
                    if len(buf) > lag:
                        old, om = buf.pop(0)
                        med = float(np.median(means))
                        cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
                        oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
                        d = cv2.absdiff(cur, oldc)
                        vals = []
                        for name in ('near', 'all'):
                            mm = ((d > THR) & (masks[name] > 0)).astype(np.uint8)
                            mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                            n, lab, st, _ = cv2.connectedComponentsWithStats(mm, 8)
                            s = 0
                            if n > 1:
                                ar = st[1:, cv2.CC_STAT_AREA]
                                s = int(ar[ar >= MINAREA].sum())
                            vals.append(s / areas[name])
                        with self._m_lock:
                            self.raw.append((a + i / FPS, vals[0], vals[1]))
                            self.video_t = min(b, a + i / FPS)
                    # 「击球画」逐帧光流：已从界面撤下（VHIT_ENABLED=False），代码保留
                    if VHIT_ENABLED:
                        small = cv2.resize(fr, (VH_FLOW_W, VH_FLOW_H),
                                           interpolation=cv2.INTER_AREA)
                        prev = self._vprev
                        if prev is not None:
                            fl = cv2.calcOpticalFlowFarneback(
                                prev, small, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                            mag = np.sqrt(fl[..., 0] ** 2 + fl[..., 1] ** 2)
                            with self._m_lock:
                                self.vflow.setdefault(pi, []).append(
                                    (a + i / FPS, float(mag[vhit_mask].max())))
                        self._vprev = small
                    # 「地面活动（位移）」：俯视校正后算光流，把相邻、方向/大小相近的
                    # 箭头聚成 group（同一人的躯干四肢合并），总分 = Σ(组内箭头大小之和)²
                    gt = a + i / FPS
                    sc = 0.0
                    groups = []
                    sd = None
                    if self._gH is not None:
                        gw = cv2.warpPerspective(fr, self._gH, (GR_W, GR_H),
                                                 flags=cv2.INTER_LINEAR)
                        # 「地面活动（位移）」：俯视校正后算光流并聚成 group
                        if FLOW_ENABLED and self._gprev is not None:
                            gfl = cv2.calcOpticalFlowFarneback(
                                self._gprev, gw, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                            groups = _ground_groups(gfl)
                            sc = min(1.0, math.sqrt(sum(g[5] for g in groups)) /
                                     GR_SCORE_NORM)
                        self._gprev = gw
                        # 「地面活动（帧差）」：只关心「两帧不同区域的面积」。
                        # 每格 |Δ| >= 噪声阈值记 1，按该格在原画面的面积加权，加总后平方。
                        g48 = cv2.resize(gw, (GR_RW, GR_RH), interpolation=cv2.INTER_AREA)
                        # 固定 0.1 s 时间基线（30 fps 时隔 3 帧、10 fps 时隔 1 帧），
                        # 这样阈值/归一化与帧率无关。
                        if self._gprev48 is None:
                            self._gprev48 = []
                        self._gprev48.append(g48)
                        if len(self._gprev48) > GR_DIFF_LAG:
                            dm = cv2.absdiff(g48, self._gprev48.pop(0))
                            mk = dm >= GR_DIFF_THR
                            area = float(self._gW[mk].sum()) if (self._gW is not None and mk.any()) else 0.0
                            sd = min(1.0, (area / GR_AREA_REF) ** 2)
                    # 人形检测：每帧都跑，结果随行下发/落盘
                    people = None
                    if PEOPLE_ENABLED and i % GR_PEOPLE_EVERY == 0:
                        try:
                            import app_server
                            pr = app_server._detect_people_img(
                                color, None, gt,
                                bands=False, crop=self._det_crop,
                                poly=self._det_poly, ground=self._det_ground)
                            people = []
                            for q in (pr.get('people') or []):
                                row = [round(float(q['bbox'][0]), 4),
                                       round(float(q['bbox'][1]), 4),
                                       round(float(q['bbox'][2]), 4),
                                       round(float(q['bbox'][3]), 4),
                                       round(float(q['score']), 3)]
                                # 17 个 COCO 关键点依次展平；老数据没有这一截
                                for kx, ky, kc in (q.get('kpts') or []):
                                    row += [round(float(kx), 4),
                                            round(float(ky), 4),
                                            round(float(kc), 3)]
                                people.append(row)
                        except Exception:
                            people = None
                    slot = int(round(gt * GR_SAVE_HZ))
                    keep = slot != self._g_save_n
                    if keep:
                        self._g_save_n = slot
                        with self._m_lock:
                            self.gflow.setdefault(pi, []).append(
                                [round(gt, 3), round(sc, 4), groups,
                                 None if sd is None else round(sd, 4), people])
                    i += 1
            except Exception as e:
                self.error = 'video: ' + str(e)[:200]
            finally:
                try:
                    p.stdout.close()
                    p.wait(timeout=3)
                except Exception:
                    pass
            # 等这一遍的音频也算完再换下一段。
            # 48 kHz 6 频带比画面解码慢一点；不等的话视频先换段，
            # 上一段末尾那几秒的击球就再也不会被发布（_publish 只处理当前 pass）。
            while (not self.stopped and not self.done_audio
                   and pi not in self.audio_pass_done):
                time.sleep(0.05)
            # 记下这一遍实际扫到哪：信号轨道落盘时按它覆盖旧数据。
            # 这一遍正常跑完就算整段覆盖完 —— 视频流往往比容器短一点点
            # （末帧时间 < 容器时长），按 video_t 记账会留下一条永远补不上的假缺口。
            with self._m_lock:
                done = (not self.stopped) and not self.error
                # 画面账本：这一遍画面解码到哪（音频的分析进度另记在 cov_hits）
                end = b if done else max(a, min(b, self.video_t))
                self.cov.append((a, max(a, end)))
        self.done_video = True

    def _audio_reader(self):
        """48 kHz 读音频，按 4 秒一片算 audio48 的候选。

        为什么切片而不是整段算：3 小时视频整段 48 kHz 单声道有 2 GB，存不下。
        每片多取前后各 1 秒做上下文（onset 要回看 250 ms，高频衰减要往后看 500 ms），
        只把中间 4 秒里的候选收进来，边缘效应落在片外。
        """
        for pi, (a, b) in enumerate(self.passes):
            if self.stopped:
                break
            with self._a_lock:
                self.apass = pi
                self.ev48[pi] = []
                self.h48[pi] = {'decided': float(a), 'hits': []}
                self.audio_t_by_pass[pi] = float(a)
                self.ev_t_by_pass[pi] = float(a)
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % a,
                   '-to', '%.3f' % b, '-i', self.path, '-map', '0:a:0?', '-vn',
                   '-ac', '1', '-ar', str(AUDIO_HZ), '-f', 'f32le', '-']
            p = subprocess_popen(cmd)
            self.procs.append(p)
            buf = np.zeros(0, np.float32)
            buf_t = float(a)      # buf[0] 对应的绝对时间
            emit = float(a)       # 已收到哪一秒为止（下一片从这里开始）
            try:
                while not self.stopped:
                    if self.pause:
                        time.sleep(0.1)
                        continue
                    raw = p.stdout.read(AUDIO_HZ * 4)     # 约 1 秒
                    if not raw:
                        break
                    x = np.frombuffer(raw, dtype='<f4')
                    buf = np.concatenate([buf, x]) if len(buf) else x.astype(np.float32, copy=True)
                    buf_end = buf_t + len(buf) / AUDIO_HZ
                    while emit + A_STEP + A_PAD <= buf_end:
                        self._emit48(pi, buf, buf_t, max(buf_t, emit - A_PAD),
                                     emit + A_STEP + A_PAD, emit, emit + A_STEP)
                        emit += A_STEP
                        self._publish_aux()      # 球鞋/脚步随分析进度实时写入
                        # 丢掉不再需要的样本（保留 0.2 秒余量，避免切片越界）
                        keep_t = emit - A_PAD - 0.2
                        k = int(round((keep_t - buf_t) * AUDIO_HZ))
                        if k > 0:
                            buf = buf[k:]
                            buf_t += k / AUDIO_HZ
                    with self._a_lock:
                        self.audio_t_by_pass[pi] = buf_end
            except Exception as e:
                self.error = (self.error + ' ' if self.error else '') + 'audio: ' + str(e)[:200]
            finally:
                try:
                    p.stdout.close()
                    p.wait(timeout=3)
                except Exception:
                    pass
                # 收尾：把最后不足 4 秒的尾巴也算掉
                buf_end = buf_t + len(buf) / AUDIO_HZ
                if buf_end > emit + 1e-6:
                    self._emit48(pi, buf, buf_t, max(buf_t, emit - A_PAD),
                                 buf_end, emit, buf_end + 1e-6)
                with self._a_lock:
                    self.audio_t_by_pass[pi] = max(buf_end, emit)
                    self.audio_pass_done.add(pi)
                    # 声音击球账本：这一遍音频真正分析到哪
                    self.cov_hits.append(
                        (a, max(a, min(b, float(self.ev_t_by_pass.get(pi, a))))))
        self.done_audio = True

    def _emit48(self, pi, buf, buf_t, w0, w1, t_from, t_to):
        """分析 [w0, w1] 这段音频，把落在 [t_from, t_to) 的候选收进 ev48。"""
        i0 = max(0, int(round((w0 - buf_t) * AUDIO_HZ)))
        i1 = min(len(buf), int(round((w1 - buf_t) * AUDIO_HZ)))
        if i1 - i0 < audio48.NFFT:
            return
        off = buf_t + i0 / AUDIO_HZ
        # 「声音频谱」实时列：直接用这段已解码的 48 kHz 音频算，不另外读一遍
        try:
            db, tcols = audio48.spec_grid(buf[i0:i1], AUDIO_HZ, off, t_from, t_to)
            if len(tcols):
                step = audio48.SPEC_STEP
                with self._m_lock:
                    for tc, row in zip(tcols.tolist(), db):
                        self._spec_cols[int(round(tc / step))] = row
        except Exception:
            pass
        t_rel, E, FLAT, FLAT2 = audio48.band_env(buf[i0:i1])
        ev = audio48.candidates(None, t_rel, E, FLAT, FLAT2)
        new = []
        for e in ev:
            t = e['t'] + off
            if t_from - 1e-6 <= t < t_to - 1e-6:
                # 鞋声判据用的「宽带度」：需要原始音频，所以在这一层算好存进候选
                e['cover2'] = audio48.excess_cover(buf[i0:i1], e['t'])
                e['harm'] = audio48.harmonicity(buf[i0:i1], e['t'])
                e['t'] = float(t)
                new.append(e)
        with self._a_lock:
            # 候选前沿一定要推进，哪怕这一片一个候选都没有
            self.ev_t_by_pass[pi] = max(self.ev_t_by_pass.get(pi, 0.0), float(t_to))
            if not new:
                return
            self.ev48.setdefault(pi, []).extend(new)
            # 时间轴「击球声」信号轨道：仍展示基础合格候选（声压抬升强度），
            # 不展示 balanced 判据之后的结果，方便肉眼核对"它听到了什么"。
            for e in new:
                if (e['rise'] >= audio48.HIT_RISE and e['lf6'] <= audio48.HIT_LF6
                        and e['d_hf'] <= audio48.HIT_DHF and e['hf'] >= audio48.HIT_HFMIN):
                    self.display_hits.append(
                        (round(e['t'], 2), round(min(3.0, e['rise'] / 8.0), 2)))

    @staticmethod
    def _hf_floor(times, hfs):
        """按本视频最近 ADAPT_WIN 秒的候选高频 p85 给每个候选定门槛。

        audio48 标定的 HIT2_HF=-7.5 dB 是绝对电平，annot 上恰好等于候选高频 p85；
        但换一部录音电平不同的视频（3 小时那片 p50 就高 16 dB）绝对门槛会失效。
        """
        def f(e):
            t = e['t']
            i = int(np.searchsorted(times, t, side='right'))
            j = int(np.searchsorted(times, t - ADAPT_WIN))
            if i - j >= ADAPT_MIN:
                return float(np.percentile(hfs[j:i], ADAPT_PCT))
            return float(audio48.HIT2_HF)
        return f

    def _hits(self, until, final=False):
        """截至 until（绝对秒）的「机标击球（声音）」——纯音频，不扣画面门控。

        每 4 秒一片算出来的候选先攒着；balanced 判据要看「±2 秒内还有没有别的
        击球」，所以默认迟 A_COMMIT=2 秒才定稿（收尾 final=True 时全部放行）。
        每块最多处理 10 秒，窗口前后各带 2 秒，保证 NMS / 邻近击球计数不缺上下文。
        """
        pi = self.vpass
        with self._a_lock:
            ev = self.ev48.get(pi)
            if ev is None:
                return []
            st = self.h48.setdefault(pi, {'decided': float(self.passes[pi][0])
                                          if pi < len(self.passes) else 0.0, 'hits': []})
            # 候选比读取位置落后约 5 秒（要等够分析窗的上下文），
            # 提交必须按「候选前沿」算，否则最近 2 秒的未来击球还没进候选表，
            # balanced 的 n_near 会把真击球当成孤立点丢掉。
            ev_until = float(self.ev_t_by_pass.get(pi, 0.0))
            commit = min(float(until), ev_until)
            if not final:
                commit -= A_COMMIT
            if commit <= st['decided'] + 1e-9:
                return st['hits']
            times = np.fromiter((e['t'] for e in ev), float, len(ev))
            hfs = np.fromiter((e['hf'] for e in ev), float, len(ev))
            floor = self._hf_floor(times, hfs)
            while st['decided'] < commit - 1e-9:
                seg_to = min(commit, st['decided'] + 10.0)
                j0 = int(np.searchsorted(times, st['decided'] - 2.0))
                j1 = int(np.searchsorted(times, seg_to + 2.0, side='right'))
                win = ev[j0:j1]
                if win:
                    hs = audio48.detect_hits(win, 'balanced', hf_floor=floor,
                                             block=_nms_block)
                    for h in drop_shoe_hits(hs, ev, times):
                        if st['decided'] - 1e-9 <= h['t'] <= seg_to + 1e-9:
                            st['hits'].append((float(h['t']), float(h.get('_s', 0.0))))
                st['decided'] = seg_to
            return st['hits']


    # ---------- 信号整理 ----------
    def _smooth(self):
        with self._m_lock:
            if len(self.raw) == self._raw_n:
                return
            if len(self.raw) < self._raw_n:
                # 换 pass（raw 归零重来）：display 的消费计数也要归零
                self._disp_shown = 0
            n = len(self.raw)
            order = sorted(range(n), key=lambda i: self.raw[i][0])
            ts = np.fromiter((self.raw[i][0] for i in order), float, n)
            vn = np.fromiter((self.raw[i][1] for i in order), float, n)
            va = np.fromiter((self.raw[i][2] for i in order), float, n)
            self._mt, self._mn = ts, centered_mean(vn)
            self._ma = centered_mean(va)
            self.motion = list(zip(ts.tolist(), self._mn.tolist()))
            # 给时间轴「运动量」轨道用：按解码顺序给出平滑值。
            # 第二遍回片头时时间会倒退，直接切排序后的数组会取错点，
            # 所以这里把平滑值映射回 raw 的原始顺序。
            sm = np.empty(n, float)
            sm[order] = self._mn
            self._disp_mot = [(self.raw[i][0], float(sm[i])) for i in range(n)]
            self._raw_n = n

    def _mpeak(self, t, span=0.5):
        """击球附近的近场/全场运动峰值。
        帧差本身滞后约 0.3s、再加居中平滑，窗口整体前移 0.1s 与击球声对齐。"""
        with self._m_lock:
            if not len(self._mt):
                return 0.0, 0.0
            i0 = int(np.searchsorted(self._mt, t - span * 0.5 + PEAK_BIAS))
            i1 = int(np.searchsorted(self._mt, t + span * 1.5 + PEAK_BIAS, side='right'))
            if i1 <= i0:
                return 0.0, 0.0
            return float(self._mn[i0:i1].max()), float(self._ma[i0:i1].max())

    def _mmean_between(self, a, b):
        with self._m_lock:
            if not len(self._mt):
                return 0.0
            i0 = int(np.searchsorted(self._mt, a))
            i1 = int(np.searchsorted(self._mt, b, side='right'))
            if i1 <= i0:
                return 0.0
            return float(self._mn[i0:i1].mean())

    # ---------- 判据 ----------
    def _core(self, hits):
        """回合切分用的核心击球：在纯音频击球上再加「画面近场有动作」的门控。

        纯音频分不开邻场/练习击球（声纹与本场完全一致），画面门控是切回合时
        唯一能压住它们的证据；但这条门控不该影响「机标击球（声音）」轨道，
        所以 auto_hits 发布的是门控前的 _audio_hits。
        """
        core = []
        for t, s in hits:
            if s < STRENGTH:
                continue
            npk, apk = self._mpeak(t)
            if npk >= NEAR_PEAK or (apk >= ALL_PEAK and npk >= NEAR_MIN):
                core.append((t, s))
        # audio48 的 NMS 已保证同一次击球 0.30s 内只留一个，这里不再重复抑制
        return core

    def _segment(self, hits, end_bound, final=False, gated=True):
        """切回合。gated=True 时先过 _core（离线实验用）；线上传 gated=False，
        hits 本身就是融合击球，回合判断只用这一路输入。"""
        core = self._core(hits) if gated else list(hits)
        self._valid = core
        chains, cur = [], []
        for h in core:
            if cur and h[0] - cur[-1][0] > self.gap:
                chains.append(cur)
                cur = []
            cur.append(h)
        if cur:
            chains.append(cur)
        times = [h[0] for h in hits]
        segs = []
        for c in chains:
            if len(c) < MIN_HITS:
                continue
            a, b = c[0][0], c[-1][0]
            i = times.index(a)
            while i - 1 >= 0:
                t = times[i - 1]
                npk, _ = self._mpeak(t)
                if a - t > EDGE_SPAN or npk < EDGE_PEAK:
                    break
                a = t
                i -= 1
            j = times.index(b)
            while j + 1 < len(times):
                t = times[j + 1]
                npk, _ = self._mpeak(t)
                if t - b > EDGE_SPAN or npk < EDGE_PEAK:
                    break
                b = t
                j += 1
            if b - a < MIN_SPAN:
                continue
            segs.append(dict(start=max(self.pass_start, a - PRE),
                             end=min(end_bound, b + POST),
                             hits=len(c), last=b))
        out = []
        for s in sorted(segs, key=lambda x: x['start']):
            if out and s['start'] - out[-1]['end'] <= MERGE_GAP:
                out[-1]['end'] = max(out[-1]['end'], s['end'])
                out[-1]['hits'] += s['hits']
                out[-1]['last'] = max(out[-1]['last'], s['last'])
            else:
                out.append(s)
        out = self._split_valleys(out, final)
        self._last_seg = None
        for g in out:
            g['duration'] = round(g['end'] - g['start'], 2)
            mot = self._mmean_between(g['start'], g['end'])
            g['motion'] = round(mot, 4)
            g['intensity'] = round(min(1.5, mot / 0.04), 2)
            g['score'] = round(g['duration'] * g['intensity'], 1)
        return out

    def _split_valleys(self, segs, final):
        """段内长时间没动作且几乎没有击球 → 在两段之间切一刀"""
        out = []
        for g in segs:
            a, b = g['start'], g['end']
            if b - a < VALLEY_MIN_SEG:
                out.append(g)
                continue
            with self._m_lock:
                i0 = int(np.searchsorted(self._mt, a + 0.4))
                i1 = int(np.searchsorted(self._mt, b - 0.4))
                ts = self._mt[i0:i1]
                vs = self._mn[i0:i1]
            best = None
            s = None
            for k in range(len(vs)):
                if vs[k] < VALLEY_LOW:
                    if s is None:
                        s = k
                    if ts[k] - ts[s] >= VALLEY_RUN:
                        if best is None or (ts[k] - ts[s]) > (ts[best[1]] - ts[best[0]]):
                            best = (s, k)
                else:
                    s = None
            if best is not None:
                t0, t1 = float(ts[best[0]]), float(ts[best[1]])
                nh = sum(1 for t, _ in self._valid if t0 <= t <= t1)
                cut = (t0 + t1) / 2
                if nh <= VALLEY_HITS and cut - a >= 1.2 and b - cut >= 1.2:
                    out.append(dict(start=round(a, 2), end=round(cut, 2),
                                    hits=g['hits'], last=g['last']))
                    out.append(dict(start=round(cut, 2), end=round(b, 2),
                                    hits=g['hits'], last=g['last']))
                    continue
            out.append(g)
        return out

    def _live_range(self, hits):
        v = self._valid
        if not v:
            return None
        i = len(v) - 1
        while i > 0 and v[i][0] - v[i - 1][0] <= self.gap:
            i -= 1
        a = v[i][0] - PRE
        a = max(a, v[i][0] - MAX_PULL, self.pass_start)
        end = min(self.video_t, v[-1][0] + POST)
        if end - a < 0.4:
            return None
        return dict(start=round(a, 2), end=round(end, 2))

    # ---------- 写回 ----------
    def _cov_motion_now(self):
        """画面运动量目前扫到哪（含正在扫的这一遍）。"""
        rs = list(self.cov)
        a = self.pass_start
        b = min(self.pass_end, max(self.video_t, a))
        if b - a > 0.05:
            rs.append((a, b))
        return rs

    def _cov_hits_now(self):
        """声音击球目前分析到哪（音频比画面慢，二者不能混用）。"""
        rs = list(self.cov_hits)
        a = self.pass_start
        b = min(max(self.video_t, a), max(a, self._audio_pos()))
        if b - a > 0.05:
            rs.append((a, b))
        return rs

    def _fused_hits(self):
        """融合击球（声音信心 + 画面信心过阈值）：回合判断唯一使用的击球输入。

        融合异常时退回纯音频击球，避免整段消失（正常不会走到这里）。
        """
        ah = [(float(t), float(s)) for t, s in (self._audio_hits or [])]
        try:
            if not ah:
                return []
            return hit_fusion.fuse_confs(hit_fusion.audio_conf(ah), self._vconf)
        except Exception:
            return ah

    def _fused_anchor_times(self, lo=None, hi=None):
        """把当前纯音频击球和画面峰融合成「机标击球」，返回达到阈值的锚点时间。

        画面信心是静态的（self._vconf，作业开始时算好），这里只随音频进度重算
        声音信心和配对。融合异常时退回纯音频击球，避免球落整段消失。
        """
        times = [t for t, _ in self._fused_hits()]
        if lo is not None:
            times = [t for t in times if t >= lo]
        if hi is not None:
            times = [t for t in times if t <= hi]
        return times

    def _publish_aux(self):
        """把本遍已经分析完的声音分成「球鞋·持续 / 球鞋·短促 / 脚步」实时写回。

        由音频循环每 4 秒调一次，时间轴就能边扫边出点，而不是等整遍结束。
        """
        if not AUX_TRACKS_ENABLED:
            return
        try:
            import app_server
        except Exception:
            return
        st = app_server.get_state(self.path)
        a = self.pass_start
        b = max(a, min(float(self.pass_end), max(a, self._audio_pos())))
        if b - a < 0.2:
            return
        try:
            evp = self.ev48.get(self.vpass) or []
            cont, burst, foot = [], [], []
            hit_ts = [float(h[0]) for h in (self._audio_hits or [])]
            for e in evp:
                t = float(e['t'])
                if t < a - 0.05 or t > b + 0.05:
                    continue
                if float(e.get('rise') or 0.0) >= 10 and _narrow_impact(e):
                    (cont if float(e.get('d_hf') or 0.0) >= 80 else burst).append(round(t, 2))
                bb = e.get('b') or (0.0,) * 6
                low = float(max(bb))
                if (float(e.get('rise') or 0.0) >= 14
                        and float(e.get('hf') or 0.0) - low <= -18
                        and int(max(range(len(bb)), key=lambda i: bb[i])) <= 1
                        and all(abs(t - h) > 0.45 for h in hit_ts)):
                    foot.append(round(t, 2))
            with app_server.STATE_LOCK:
                for key, vals in (('auto_shoe_cont', cont),
                                  ('auto_shoe_burst', burst),
                                  ('auto_footstep', foot)):
                    old = [float(x) for x in (st.get(key) or [])
                           if float(x) < a - 0.05 or float(x) > b + 0.05]
                    st[key] = sorted(set(round(v, 2) for v in old + vals))
            # 机标球落（声音）：随音频分析进度每 4 秒增量写入，
            # 不必等整遍扫完（否则多段补扫时只有最后一段能看到球落）。
            # 锚点用「声音+画面融合击球」（hit_fusion），不再直接用纯音频击球；
            # 往前多看 3 s：球落可能落在 [锚点+0.4, 锚点+2.6]，靠近 a 的锚点
            # 其落点可能刚好越过分段边界。
            try:
                anchors = self._fused_anchor_times(a - 3.0, b + 0.05)
                lands = (audio48.detect_landings(evp, anchors, anchors)
                         if evp and anchors else [])
                newl = [round(float(l['t']), 2) for l in lands
                        if a - 0.05 <= l['t'] <= b + 0.05]
                with app_server.STATE_LOCK:
                    oldl = [float(x) for x in (st.get('auto_lands') or [])
                            if float(x) < a - 0.05 or float(x) > b + 0.05]
                    st['auto_lands'] = sorted(set(round(v, 2) for v in oldl + newl))
            except Exception:
                pass
        except Exception:
            pass

    def _publish(self, final=False):
        try:
            import app_server
        except Exception:
            return
        st = app_server.get_state(self.path)
        # 只用「音频也分析完了」的那一段：画面往往跑在前面，停下时
        # 不能把没做过音频分析的区间写进 auto_hits / coverage。
        a = self.pass_start
        b = min(max(self.video_t, a), max(a, self._audio_pos()))
        keep = []
        for g in st['auto']:
            if g['end'] <= a + 0.05 or g['start'] >= b - 0.05:
                keep.append(dict(g))      # 完全不在这遍范围内：保留
            elif g['start'] < a - 0.05 or g['end'] > b + 0.05:
                # 跨过这一遍的边界（起点或终点）：保留。
                # 跨终点这一支原来漏了 —— 上一遍算出的、伸到这一遍之后的回合
                # 会在这一遍收尾时被整段删掉（两个 pass 之间正好卡着一个回合）。
                keep.append(dict(g))
        for seg in self.segments:
            if seg['end'] <= a or seg['start'] >= b:
                continue
            if not final and seg['last'] + OPEN_LAG > b:
                continue                       # 还没结束，先不写死
            keep.append({k: v for k, v in seg.items() if k != 'last'})
        keep.sort(key=lambda x: x['start'])
        merged = []
        for g in keep:
            if merged and g['start'] <= merged[-1]['end']:
                m = merged[-1]
                if g['end'] > m['end']:
                    m['end'] = g['end']
                    m['duration'] = round(m['end'] - m['start'], 2)
                    m['score'] = round(m['duration'] * m.get('intensity', 1), 1)
                m['hits'] = max(m.get('hits', 0), g.get('hits', 0))
                m['intensity'] = max(m.get('intensity', 1), g.get('intensity', 1))
            else:
                merged.append(dict(g))
        with app_server.STATE_LOCK:
            st['auto'] = merged
            # 机标击球（声音）：发布「纯音频」结果（门控前）。
            # 门控只用于切回合，不该把时间轴上的声音击球点也过滤掉——
            # 那正是用户看到「机标击球（声音）与人标可闻击球差很多」的原因。
            hits = [h for h in (st.get('auto_hits') or [])
                    if h[0] < a - 0.05 or h[0] > b + 0.05]
            for t, s in self._audio_hits:
                if a - 0.05 <= t <= b + 0.05:
                    hits.append([round(t, 2), round(float(s), 2)])
            hits.sort(key=lambda x: x[0])
            st['auto_hits'] = hits
            # 机标球落（声音）：这一遍音频扫完就算一次（不能只在整个作业收尾时算，
            # 否则多段补扫时只有最后一段有球落）。以本遍的纯音频击球为锚，
            # 找每个锚点之后 0.4–2.6 s 内「高频暗、低频衰减慢」的冲击。
            if AUX_TRACKS_ENABLED and (final or self.vpass in self.audio_pass_done):
                try:
                    evp = self.ev48.get(self.vpass) or []
                    anchors = self._fused_anchor_times()
                    lands = (audio48.detect_landings(evp, anchors, anchors)
                             if evp and anchors else [])
                    olds = [float(x) for x in (st.get('auto_lands') or [])
                            if float(x) < a - 0.05 or float(x) > b + 0.05]
                    newl = [round(float(l['t']), 2) for l in lands
                            if a - 0.05 <= l['t'] <= b + 0.05]
                    st['auto_lands'] = sorted(olds + newl)
                except Exception:
                    pass
            # 机标球鞋 / 脚步：每一遍音频扫完就发布本遍结果（实时）
            # 三条轨道已按用户要求停用（AUX_TRACKS_ENABLED=False），代码保留。
            if AUX_TRACKS_ENABLED:
                try:
                    evp = self.ev48.get(self.vpass) or []
                    cont, burst, foot = [], [], []
                    hit_ts = [float(h[0]) for h in self._audio_hits]
                    for e in evp:
                        t = float(e['t'])
                        if t < a - 0.05 or t > b + 0.05:
                            continue
                        if float(e.get('rise') or 0.0) >= 10 and _narrow_impact(e):
                            (cont if float(e.get('d_hf') or 0.0) >= 80 else burst).append(round(t, 2))
                        bb = e.get('b') or (0.0,) * 6
                        low = float(max(bb))
                        if (float(e.get('rise') or 0.0) >= 14
                                and float(e.get('hf') or 0.0) - low <= -18
                                and int(max(range(len(bb)), key=lambda i: bb[i])) <= 1
                                and all(abs(t - h) > 0.45 for h in hit_ts)):
                            foot.append(round(t, 2))
                    for key, vals in (('auto_shoe_cont', cont),
                                      ('auto_shoe_burst', burst),
                                      ('auto_footstep', foot)):
                        old = [float(x) for x in (st.get(key) or [])
                               if float(x) < a - 0.05 or float(x) > b + 0.05]
                        st[key] = sorted(set(round(v, 2) for v in old + vals))
                except Exception:
                    pass
            st['detectedUntil'] = round(max(st.get('detectedUntil', 0), b), 1)
            # 三本账分开记：画面运动量 / 声音击球 / 回合段。
            # 一次扫描里三者速度不同（画面约 15 倍速、音频约 6 倍速），
            # 合成一本就会用画面的位置给「音频还没分析」的区间记假账。
            def _ledger(key, ranges):
                cov = gapfill.merge(list(st.get(key) or []) + ranges)
                st[key] = [[round(x, 2), round(y, 2)] for x, y in cov]

            bm = min(self.pass_end, max(self.video_t, a))
            _ledger('coverage_motion',
                    list(self.cov) + ([(a, bm)] if bm - a > 0.05 else []))
            hr = list(self.cov_hits) + ([(a, b)] if b - a > 0.05 else [])
            _ledger('coverage', hr)                     # 兼容旧字段 = 声音击球账本
            bseg = max(a, b - OPEN_LAG)                 # 末拍后要静 1.2s 才敢定段
            _ledger('coverage_seg',
                    [(x, min(y, bseg)) for x, y in hr if min(y, bseg) - x > 0.05])

        # 机标回合的最终版：击球声链 + 发球画 + 死球画统一在后端算，
        # 前端只负责显示。放在锁外算（整片约 0.1 s），避免卡住界面轮询。
        try:
            import rally_plan
            with app_server.STATE_LOCK:
                hits_all = [list(h) for h in (st.get('auto_hits') or [])]
            sig = app_server.ground_sig(self.path)     # 先取签名：戳不能比数据新
            g = app_server.load_ground(self.path)
            sdiff = g.get('sdiff') or []
            final_rounds = rally_plan.build(hits_all, sdiff)
            with app_server.STATE_LOCK:
                st['auto_final'] = final_rounds
                st['auto_final_stamp'] = app_server.auto_final_stamp(self.path, hits_all, sig)
        except Exception:
            pass

    def _audio_pos(self):
        """这一遍音频真正分析到哪（秒）。

        画面解码比 48 kHz 音频快得多，`video_t` 会一路跑到前面去；如果拿它当
        「已扫到哪」，中途停下就会把根本没做过音频分析的区间记成已覆盖，
        以后缺口调度再也不会回来补。所以进度/覆盖账本一律用这个值。
        """
        pi = self.vpass
        with self._a_lock:
            front = float(self.ev_t_by_pass.get(pi, 0.0))
        return min(float(self.video_t), front)

    def _motion_pos(self):
        """画面运动量解码到哪（画面比音频快，所以单独一根线）。"""
        return min(float(self.pass_end), max(float(self.video_t), float(self.pass_start)))

    def _seg_pos(self):
        """回合段定稿到哪：末拍之后还要静 1.2 s 才敢定段。"""
        return max(float(self.pass_start), self._audio_pos() - OPEN_LAG)

    def _done_seconds(self):
        done = 0.0
        for i, (a, b) in enumerate(self.passes):
            if i < self.vpass:
                done += b - a
            elif i == self.vpass:
                done += max(0.0, min(b, self.video_t, self._audio_pos()) - a)
        return done

    def _recompute_vhit(self, final=False):
        """用扫描到现在的逐帧光流，实时算「击球画」曲线与画面峰。

        口径沿用 scene_hit.py（远区光流最大值、0.25 s 平滑、p90 定峰）；
        差别只有两处，都是为了「边扫边出」：
        * 平滑是因果的（只用当前帧及以前），不再用居中窗；
        * 归一化用最近 VH_WIN 秒的 p50/p99.5（扫的时候拿不到全片分位数）。
        分数只对「新解出来的帧」追加，不再回头重算，保证已下发的曲线不跳变。
        """
        pi = self.vpass
        with self._m_lock:
            flow = list(self.vflow.get(pi) or [])
        n_done = int(self._vscored.get(pi, 0))
        if len(flow) <= n_done or len(flow) < 3:
            if final:
                # 收尾时若还有没确认的峰，直接确认（否则末尾一拍会丢）
                pk = self._vpeak.get(pi) or {}
                if pk.get('t') is not None:
                    self._vev.setdefault(pi, []).append(
                        [round(pk['t'], 2), round(pk['v'], 3)])
                    pk['t'] = None
                self._rebuild_vhit()
            return
        T = np.fromiter((p[0] for p in flow), np.float64, len(flow))
        F = np.fromiter((p[1] for p in flow), np.float64, len(flow))
        win = max(1, int(round(VH_SMOOTH * FPS)))
        S = np.convolve(F, np.ones(win, np.float64))[:len(F)] / win   # 因果平滑
        m = T >= (T[-1] - VH_WIN)
        nw = int(m.sum())
        if nw >= 20:
            lo = float(np.percentile(S[m], 50))
            hi = float(np.percentile(S[m], 99.5))
        else:
            lo = hi = 0.0
        if not np.isfinite(hi - lo) or (hi - lo) < 0.5:
            # 滚动窗里还没出现挥拍（分位差过小）：退回这一段的全量分位数，
            # 否则分母趋 0，噪声会被放大成一片满分。
            lo = float(np.percentile(S, 50))
            hi = float(np.percentile(S, 99.5))
        span = max(0.5, hi - lo)
        score = np.clip((S - lo) / span, 0.0, 1.0)
        thr = max(0.05, float(np.percentile(score[m] if nw >= 20 else score, 90)))
        warm = (T[-1] - T[0]) >= VH_MIN_CTX
        app = self._vsc.setdefault(pi, [])
        evs = self._vev.setdefault(pi, [])
        pk = self._vpeak.setdefault(pi, {'t': None, 'v': 0.0})
        with self._m_lock:
            for i in range(n_done, len(F)):
                t = float(T[i])
                v = float(score[i])
                app.append([round(t, 2), round(v, 3)])
                if not warm:
                    continue
                # 因果定峰：超过阈值后先记峰值，等它回落到阈值以下
                # 且至少隔了 VH_PEAK_GAP 才确认（和离线 NMS 同口径）。
                if v >= thr:
                    if pk['t'] is None:
                        pk['t'], pk['v'] = t, v
                    elif t - pk['t'] < VH_PEAK_GAP:
                        if v > pk['v']:
                            pk['t'], pk['v'] = t, v
                    else:
                        evs.append([round(pk['t'], 2), round(pk['v'], 3)])
                        pk['t'], pk['v'] = t, v
                elif pk['t'] is not None and t - pk['t'] >= VH_PEAK_GAP:
                    evs.append([round(pk['t'], 2), round(pk['v'], 3)])
                    pk['t'] = None
            if final and pk['t'] is not None:
                # 收尾：末尾那个峰还没等到回落，直接确认
                evs.append([round(pk['t'], 2), round(pk['v'], 3)])
                pk['t'] = None
            self._vscored[pi] = len(F)
        self._rebuild_vhit()

    def _rebuild_vhit(self):
        """把各 pass 的曲线/峰合并成时间有序的一份，并重算画面信心。"""
        with self._m_lock:
            curve = sorted((p for lst in self._vsc.values() for p in lst),
                           key=lambda x: x[0])
            events = sorted((e for lst in self._vev.values() for e in lst),
                            key=lambda x: x[0])
            self._vcurve = curve
            self._vevents = events
        try:
            self._vconf = hit_fusion.video_conf(events, curve)
        except Exception:
            self._vconf = []

    def _recalc(self, final=False):
        self._smooth()
        if self.video_t <= self.pass_start and not self.raw:
            return
        # 「击球画」已从界面撤下：VHIT_ENABLED=False 时不重算光流/画面峰
        if VHIT_ENABLED:
            self._recompute_vhit(final)
        # 纯音频机标击球（门控前）：写进 auto_hits / 时间轴「机标击球（声音）」
        audio_hits = self._hits(self.video_t, final)
        self._audio_hits = audio_hits
        # 「运动量」轨道：把新解码出来的帧接上去
        if self._disp_mot and len(self._disp_mot) > self._disp_shown:
            for t, v in self._disp_mot[self._disp_shown:]:
                self.display_motion.append((round(float(t), 2), round(float(v), 4)))
            self._disp_shown = len(self._disp_mot)
        # 回合判断直接用击球声（与「融合击球」基本重合，用户要求去掉融合轨）。
        # auto_hits 轨道仍发布纯音频击球，是「听到了什么」的回看数据。
        fused = self._fused_hits() if VHIT_ENABLED else audio_hits
        self.segments = self._segment(fused, self.video_t, final, gated=False)
        last = self._valid[-1][0] if self._valid else -1e9
        self.in_rally = bool(self.video_t - last <= LIVE_GAP)
        self.live = self._live_range(audio_hits) if self.in_rally else None
        self._publish(final)

    def _persist_vhit_spec(self, force=False):
        """把实时的击球画曲线/峰点、频谱列落盘（渲染频谱 PNG 较重，按 VH_SAVE 节流）。"""
        now = time.time()
        if not force and now - self._v_saved < VH_SAVE:
            return
        self._v_saved = now
        try:
            import app_server
        except Exception:
            return
        try:
            with self._m_lock:
                curve = list(self._vcurve)
                events = list(self._vevents)
            if curve:
                app_server.merge_vhit_track(self.path, curve, events,
                                            self._cov_motion_now())
        except Exception:
            pass
        # 「场地活动」曲线 + 每帧最多 4 个人（group）的位置/位移
        try:
            with self._m_lock:
                grows = sorted((r for lst in self.gflow.values() for r in lst),
                               key=lambda x: x[0])
            if grows:
                app_server.merge_ground_track(
                    self.path,
                    [[r[0], r[1]] for r in grows],
                    [[r[0], r[2]] for r in grows if r[2]],
                    [[r[0], r[3]] for r in grows if len(r) > 3 and r[3] is not None],
                    [[r[0], r[4]] for r in grows if len(r) > 4 and r[4] is not None],
                    self._cov_motion_now())
        except Exception:
            pass
        try:
            with self._m_lock:
                cols = dict(self._spec_cols)
            if cols:
                dur = app_server.write_live_spec(self.path, cols, self._spec_dur)
                if dur:
                    self._spec_dur = dur
                    self._vspec_rev += 1
        except Exception:
            pass

    # ---------- 主循环 ----------
    def run(self):
        try:
            t1 = threading.Thread(target=self._video_reader, daemon=True)
            t2 = threading.Thread(target=self._audio_reader, daemon=True)
            t1.start()
            t2.start()
            last = 0.0
            last_save = time.time()
            while not self.stopped:
                if self.pause:
                    time.sleep(0.15)
                    continue
                if time.time() - last > 0.9:
                    self._recalc()
                    # 频谱/击球画落盘（内部按 VH_SAVE 节流），第一次会很快写一张，
                    # 时间轴上「扫到哪显到哪」
                    self._persist_vhit_spec()
                    last = time.time()
                if time.time() - last_save > 10:
                    try:
                        import app_server
                        app_server.save_state()
                        # 顺手把信号轨道也落一次盘：作业被换掉时，
                        # 前端要靠这份缓存把上一段的曲线接回去
                        app_server.merge_signal_track(self.path, self.display_hits,
                                                      self.display_motion,
                                                      self._cov_hits_now(),
                                                      self._cov_motion_now())
                        self._persist_vhit_spec()      # 击球画 / 频谱（内部再节流）
                    except Exception:
                        pass
                    last_save = time.time()
                if self.done_video and self.done_audio:
                    break
                time.sleep(0.05)
            self._recalc(final=True)
            self.in_rally = False
            import app_server
            app_server.save_state()
        except Exception as e:
            self.error = str(e)[:300]
        finally:
            self.in_rally = False
            # 把这次采到的信号轨道（击球声 / 运动量）存到服务端，
            # 刷新页面后时间轴上还能回看，不用重新检测一遍。
            # 必须在 _finished 置位之前做完：调度线程等的就是这个标志，
            # 置早了会让新作业和这次落盘撞在一起。
            try:
                import app_server
                app_server.merge_signal_track(self.path, self.display_hits,
                                              self.display_motion,
                                              self._cov_hits_now(), self._cov_motion_now())
                self._persist_vhit_spec(force=True)
            except Exception:
                pass
            self._finished = True
            for p in self.procs:
                try:
                    p.kill()
                except Exception:
                    pass

    def kill(self):
        self.stopped = True
        for p in self.procs:
            try:
                p.kill()
            except Exception:
                pass

    def status(self, after_seg=0, after_hit=0, after_mot=0):
        with self._m_lock:
            motion = self.display_motion[after_mot:]
            n_mot = len(self.display_motion)
        hits = self.display_hits[after_hit:]
        with self._m_lock:
            # 击球画曲线按 pass 增量下发：前端 append 到自己的曲线上；
            # 画面峰是「全量替换」（峰点可能被后续数据补确认/合并）。
            new_sc = []
            lst = self._vsc.get(self.vpass) or []
            k = int(self._vpub.get(self.vpass, 0))
            if len(lst) > k:
                new_sc = lst[k:]
                self._vpub[self.vpass] = len(lst)
            vev = list(self._vevents)
            if self._vbase:
                def _in_job(t):
                    return any(a - 0.05 <= t <= b + 0.05 for a, b in self.passes)
                vev = sorted(vev + [e for e in self._vbase
                                    if not _in_job(float(e[0]))],
                             key=lambda x: float(x[0]))
            spec_rev = int(self._vspec_rev)
            # 「场地活动 / 人形检测」也按 pass 增量下发：机标过程中前端就能
            # 实时看到人数曲线和活动分，不必等扫描结束再读整份 ground_*.json。
            glst = self.gflow.get(self.vpass) or []
            gk = int(self._gpub.get(self.vpass, 0))
            new_gr = []
            if len(glst) > gk:
                new_gr = glst[gk:]
                self._gpub[self.vpass] = len(glst)
        prog = min(1.0, max(0.0, self._done_seconds() / self.total))
        alive = (not self._finished) or self.retargeting
        try:
            pos = float(self._audio_pos())
            pos_m = float(self._motion_pos())
            pos_s = float(self._seg_pos())
        except Exception:
            pos = float(self.video_t)
            pos_m = pos_s = pos
        return dict(running=alive, paused=self.pause,
                    progress=round(prog, 4), processed=round(pos, 1),
                    processed_motion=round(pos_m, 1), processed_seg=round(pos_s, 1),
                    start=self.t0, end=self.t1, error=self.error,
                    in_rally=bool(self.in_rally and not self._finished),
                    live=self.live,
                    hits=hits, motion=motion,
                    vhit_score=new_sc, vhit_events=vev,
                    ground=new_gr,
                    spec_rev=spec_rev,
                    n_hit=len(self.display_hits), n_mot=n_mot,
                    wrap=len(self.passes) > 1, pass_i=self.vpass,
                    # 这一趟要扫的区间（缺口调度会把一个缺口切成「播放头那侧 + 另一侧」
                    # 两段），前端靠它画「已扫过」的斜纹区
                    passes=[[round(a, 2), round(b, 2)] for a, b in self.passes])


class PeopleRescanJob(threading.Thread):
    """只重算人形检测（框 + 17 关键点）。

    不走音频、不算地面活动、不动覆盖账本；结果并进 ground_<key>.json 的
    people 字段，score / groups / sdiff 原样保留。用于「骨架重扫」这种
    只想更新人形数据、不想重跑整片音频分析的场景。
    """
    def __init__(self, path, start=0.0, end=0.0):
        super().__init__(daemon=True)
        self.path = path
        self.t0 = max(0.0, float(start or 0.0))
        self.t1 = float(end or 0.0)
        self.processed = 0.0
        self.running = True
        self.stopped = False
        self.error = None
        self._finished = False
        self._pending = []          # 待并入 ground json 的人形行
        self._merged_until = self.t0
        self._cur_t = self.t0
        self._proc = None

    def run(self):
        try:
            import app_server
            if self.t1 <= self.t0:
                info = app_server.probe(self.path)
                self.t1 = float(info.get('duration') or 0.0)
            court = (app_server.get_state(self.path) or {}).get('court')
            det = _court_det_region(court, W, H) if court else None
            crop = det[0] if det else None
            poly = det[1] if det else None
            ground = det[2] if det else None
            total = max(0.1, self.t1 - self.t0)
            cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error',
                   '-ss', '%.3f' % self.t0, '-t', '%.3f' % total,
                   '-i', self.path,
                   '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H),
                   '-pix_fmt', 'bgr24', '-f', 'rawvideo', '-']
            p = subprocess_popen(cmd)
            self._proc = p
            fsz = W * H
            i = 0
            last_merge = time.time()
            while not self.stopped:
                raw = p.stdout.read(fsz * 3)
                if len(raw) < fsz * 3:
                    break
                color = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                t = self.t0 + i / FPS
                pr = app_server._detect_people_img(
                    color, None, t, bands=False,
                    crop=crop, poly=poly, ground=ground)
                rows = []
                for q in (pr.get('people') or []):
                    row = [round(float(q['bbox'][0]), 4),
                           round(float(q['bbox'][1]), 4),
                           round(float(q['bbox'][2]), 4),
                           round(float(q['bbox'][3]), 4),
                           round(float(q['score']), 3)]
                    for kx, ky, kc in (q.get('kpts') or []):
                        row += [round(float(kx), 4), round(float(ky), 4),
                                round(float(kc), 3)]
                    rows.append(row)
                if rows:
                    self._pending.append([round(t, 3), rows])
                self._cur_t = t
                i += 1
                self.processed = min(total, i / FPS)
                if time.time() - last_merge >= 10:
                    self._flush()
                    last_merge = time.time()
        except Exception as e:
            self.error = str(e)[:300]
        finally:
            try:
                self._flush()
            except Exception:
                pass
            if self._proc:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self.running = False
            self._finished = True

    def _flush(self):
        """把已算出的行并进 ground json；即使没有检测到人也要清掉旧行。"""
        end = min(self.t1, self._cur_t)
        if end <= self._merged_until + 1e-6:
            self._pending = []
            return
        import app_server
        app_server.merge_people_only(self.path, self._pending,
                                     [(self._merged_until, end)])
        self._merged_until = end
        self._pending = []

    def kill(self):
        self.stopped = True
        try:
            if self._proc:
                self._proc.kill()
        except Exception:
            pass

    def status(self):
        total = max(1e-3, self.t1 - self.t0)
        return {'running': bool(self.running),
                'processed': round(self.processed, 2),
                'duration': round(total, 2),
                'progress': round(min(1.0, self.processed / total), 4),
                'error': self.error}


def trailing_mean(v, w=5):
    n = len(v)
    if not n:
        return v
    c = np.concatenate([[0.0], np.cumsum(v)])
    idx = np.arange(n)
    lo = np.maximum(0, idx - w + 1)
    return (c[idx + 1] - c[lo]) / (idx + 1 - lo)


def centered_mean(v, w=5):
    """居中滑动平均：帧差本身滞后约 0.3s，居中平滑让运动量和击球声对齐"""
    n = len(v)
    if n < 3:
        return v
    pad = w // 2
    p = np.pad(v, (pad, pad), mode='edge')
    return np.convolve(p, np.ones(w) / w, mode='valid')[:n]


def subprocess_popen(cmd):
    import subprocess
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
