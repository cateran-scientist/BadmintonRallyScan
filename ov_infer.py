"""TrackNetV3 + OpenVINO 批处理推理（GPU），输出球坐标 CSV"""
import argparse, os, time
import numpy as np, cv2
import openvino as ov

H, W, SEQ = 288, 512, 8


def load_frames(video, limit=None, start=0):
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for _ in range(start):
        cap.grab()
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
        if limit and len(frames) >= limit:
            break
    cap.release()
    return np.stack(frames)[..., ::-1], fps


def decode_heat(hm, th=0.5):
    binm = (hm > th).astype(np.uint8)
    if binm.sum() == 0:
        return 0, 0, 0
    num, lab, stats, cent = cv2.connectedComponentsWithStats(binm, 8)
    if num <= 1:
        return 0, 0, 0
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y = cent[k]
    return int(round(x)), int(round(y)), 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--ir', default=r'P:\tracknet\tracknet.xml')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--out_video', default='')
    ap.add_argument('--device', default='GPU')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--start', type=int, default=0)
    a = ap.parse_args()

    core = ov.Core()
    props = {}
    try:
        props[ov.properties.hint.performance_mode()] = ov.properties.PerformanceMode.THROUGHPUT
        props[ov.properties.hint.inference_precision()] = ov.Type.f16
    except Exception as e:
        print('hint skip', e)
    model = core.read_model(a.ir)
    cin = model.input(0).partial_shape[1].get_length()
    model.reshape({0: [-1, cin, H, W]})          # 动态 batch
    compiled = core.compile_model(model, a.device, props)
    out_port = compiled.output(0)

    frames, fps = load_frames(a.video, a.limit or None, a.start)
    n = len(frames)
    print('frames', n, 'fps', fps)
    bg = np.median(frames[np.linspace(0, n - 1, min(300, n)).astype(int)], 0).astype(np.uint8)
    bg_c = bg.transpose(2, 0, 1)

    t0 = time.time()
    xs, ys, vs = np.zeros(n, np.int32), np.zeros(n, np.int32), np.zeros(n, np.int32)
    for start in range(0, n, a.batch):
        ends = list(range(start, min(start + a.batch, n)))
        inputs = []
        for i in ends:
            lo = max(0, i - SEQ + 1)
            seq = [frames[j] for j in range(lo, i + 1)]
            if len(seq) < SEQ:                       # 开头补帧
                seq = [seq[0]] * (SEQ - len(seq)) + seq
            stack = np.concatenate([bg_c] + [f.transpose(2, 0, 1) for f in seq], 0).astype(np.float32) / 255.0
            inputs.append(stack)
        res = compiled([np.stack(inputs)])[out_port]    # (B,8,H,W)
        for k, i in enumerate(ends):
            xs[i], ys[i], vs[i] = decode_heat(res[k, -1])
    dt = time.time() - t0
    print(f'{n} 帧耗时 {dt:.1f}s => {n/dt:.2f} FPS（batch={a.batch}, device={a.device}）')

    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)
    with open(a.out_csv, 'w', encoding='utf-8') as f:
        f.write('Frame,Visibility,X,Y\n')
        for i in range(n):
            f.write(f'{i},{vs[i]},{int(xs[i]*1920/W)},{int(ys[i]*1080/H)}\n')
    print('csv ->', a.out_csv, '可见率', round(float(vs.mean()), 3))


if __name__ == '__main__':
    main()
