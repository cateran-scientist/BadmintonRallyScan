"""合成信号测试：已知真值 + 已知噪声，分离「压噪声」和「压掉真实运动」两件事。

为什么要做：上一轮用 |滤波值 − 原始值| 当失真指标，但原始值本身含噪声，
快速运动时检测误差也更大，这个指标分不清「滤波器压掉了真运动」和「原始观测本来就偏」。

做法：构造一条已知的羽毛球步法轨迹（smoothstep 分段，含急停急起），加 σ=0.04 m 高斯噪声，
再让各滤波器去恢复真值，算 RMSE（整体 / 快速段）。同时算输出抖动，得到「同抖动下谁更准」。
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from _t_foot_kern import fit_w, enbw, pascal, kern_vec  # noqa: E402

FPS = 30.0
SIGMA = 0.04          # 实测抖动水平（米）


def smoothstep(u):
    """钟形速度曲线（非多项式，避免偏向 SG）：s(0)=0, s(1)=1, s'(0)=s'(1)=0。"""
    return u - math.sin(2 * math.pi * u) / (2 * math.pi)


def make_traj(n=900, seed=0):
    """半场 6.7×3.05 内的一系列移动，每段 0.4–1.2 s，位移 0.6–3.2 m（速度约 0.5–5 m/s）。"""
    rng = np.random.default_rng(seed)
    pts = [(3.35, 1.5)]
    for _ in range(200):
        pts.append((rng.uniform(0.3, 6.4), rng.uniform(0.3, 2.75)))
    out = [np.array(pts[0])]
    i = 0
    while len(out) < n:
        seg = int(rng.uniform(0.40, 1.20) * FPS)
        a, b = np.array(pts[i]), np.array(pts[i + 1])
        for k in range(1, seg + 1):
            out.append(a + (b - a) * smoothstep(k / seg))
        i += 1
    return np.array(out[:n])


def jitter_of(y):
    d = np.diff(y, axis=0)
    return np.hypot(d[:, 0], d[:, 1])


def apply_kernel(y, kern):
    K = max(abs(k) for k in kern)
    ws = np.array([kern[k] for k in range(-K, K + 1)], float)
    ws = ws / ws.sum()
    pad = np.pad(y, ((K, K), (0, 0)), mode='edge')
    out = np.empty_like(y)
    for d in range(y.shape[1]):
        out[:, d] = np.convolve(pad[:, d], ws[::-1], mode='valid')
    return out


def main():
    truth = make_traj()
    rng = np.random.default_rng(1)
    noisy = truth + rng.normal(0, SIGMA, truth.shape)
    spd = np.r_[0.0, np.hypot(*np.diff(truth, axis=0).T)] * FPS     # m/s
    fast = spd > 2.5
    print('合成轨迹 %d 帧，噪声 σ=%.3f m；速度中位 %.2f m/s，>2.5 m/s 的帧 %d 个'
          % (len(truth), SIGMA, np.median(spd), fast.sum()))
    print('原始观测：抖动中位 %.4f  RMSE %.4f  快速段 RMSE %.4f\n'
          % (np.median(jitter_of(noisy)), np.sqrt(np.mean(np.sum((noisy - truth) ** 2, 1))),
             np.sqrt(np.mean(np.sum((noisy[fast] - truth[fast]) ** 2, 1)))))

    print('%-16s %6s %8s %9s %9s %9s' % ('核', 'ENBW', '抖动中位', 'RMSE', '快速段RMSE', '快速段偏差'))
    print('-' * 66)
    rows = []
    for K in (3, 7, 15):
        cands = [
            ('均匀 ±%d' % K, {k: 1.0 for k in range(-K, K + 1)}),
            ('三角 ±%d' % K, {k: K + 1 - abs(k) for k in range(-K, K + 1)}),
            ('SG%d ±%d' % (2, K), {k: float(v) for k, v in zip(range(-K, K + 1), fit_w(K, 2))}),
            ('SG%d ±%d' % (4, K), {k: float(v) for k, v in zip(range(-K, K + 1), fit_w(K, 4))}),
        ]
        for nm, kern in cands:
            y = apply_kernel(noisy, kern)
            err = np.sqrt(np.mean(np.sum((y - truth) ** 2, 1)))
            errf = np.sqrt(np.mean(np.sum((y[fast] - truth[fast]) ** 2, 1)))
            w = np.array([kern[k] for k in range(-K, K + 1)], float)
            w = w / w.sum()
            nv = SIGMA ** 2 * np.sum(w ** 2)
            bias = math.sqrt(max(errf ** 2 - nv, 0.0))
            rows.append((nm, enbw(w), np.median(jitter_of(y)), err, errf, bias))
    for r in rows:
        print('%-16s %6.2f %8.4f %9.4f %9.4f %9.4f' % r)
    print('\n快速段偏差 = 扣掉噪声方差后的系统偏差（米），反映「把真实急停变向压掉多少」')


if __name__ == '__main__':
    main()
