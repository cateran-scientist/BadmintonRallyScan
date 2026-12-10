# -*- coding: utf-8 -*-
"""只读基准：YOLOv8n-pose 在 256 / 320 / 640 三种输入下的单次推理耗时（GPU，f16）。"""
import statistics
import time

import numpy as np
import openvino as ov
from pathlib import Path

ROOT = Path('P:/tracknet')
core = ov.Core()
rows = []
for name, size in (('yolov8n-pose-256.onnx', 256),
                   ('yolov8n-pose-320.onnx', 320),
                   ('yolov8n-pose.onnx', 640)):
    p = ROOT / 'models' / name
    model = core.read_model(str(p))
    try:
        cm = core.compile_model(model, 'GPU', {'INFERENCE_PRECISION_HINT': 'f16'})
        dev = 'GPU'
    except Exception as e:
        cm = core.compile_model(model, 'CPU', {})
        dev = 'CPU'
    req = cm.create_infer_request()
    blob = np.random.rand(1, 3, size, size).astype(np.float32)
    for _ in range(5):
        req.infer({0: blob})
    ts = []
    for _ in range(40):
        t0 = time.perf_counter()
        req.infer({0: blob})
        ts.append((time.perf_counter() - t0) * 1000)
    rows.append((size, dev, statistics.median(ts), statistics.mean(ts), min(ts)))
    print('%4d  %s  中位 %6.2f ms  均值 %6.2f ms  最快 %6.2f ms' %
          (size, dev, statistics.median(ts), statistics.mean(ts), min(ts)))
print()
base = rows[0][2]
for size, dev, med, mean, mn in rows:
    print('%4d 相对 256 的倍数 %.2f   算力平方比 %.2f' % (size, med / base, (size / 256.0) ** 2))
