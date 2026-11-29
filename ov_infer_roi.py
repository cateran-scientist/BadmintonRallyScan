"""带 ROI 裁剪 + CLAHE 的版本，检验能否让球被咬住"""
import argparse, os, time, csv
import numpy as np, cv2
import openvino as ov

H, W, SEQ = 288, 512, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--ir', default=r'P:\tracknet\tracknet.xml')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--outdir', default=r'P:\tracknet\chk2')
    ap.add_argument('--device', default='GPU')
    ap.add_argument('--limit', type=int, default=200)
    ap.add_argument('--start', type=int, default=900)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--roi', default='0,0.26,0.78,1.0')   # x0,y0,x1,y1 (比例)
    ap.add_argument('--dump', type=int, default=6)
    a = ap.parse_args()

    fx0, fy0, fx1, fy1 = [float(x) for x in a.roi.split(',')]
    cap = cv2.VideoCapture(a.video)
    vw, vh = int(cap.get(3)), int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    x0, y0, x1, y1 = int(fx0 * vw), int(fy0 * vh), int(fx1 * vw), int(fy1 * vh)
    cw, ch = x1 - x0, y1 - y0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def prep(frame):
        c = frame[y0:y1, x0:x1]
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        g = clahe.apply(g)
        c2 = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        c2 = cv2.resize(c2, (W, H), interpolation=cv2.INTER_AREA)
        return c2[..., ::-1]

    for _ in range(a.start):
        cap.grab()
    prepped = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        prepped.append(prep(f))
        if a.limit > 0 and len(prepped) >= a.limit:
            break
    cap.release()
    n = len(prepped)
    sel = np.linspace(0, n - 1, min(300, n)).astype(int)
    bg = np.median(np.stack([prepped[i] for i in sel]), 0).astype(np.uint8).transpose(2, 0, 1)

    core = ov.Core()
    m = core.read_model(a.ir)
    cin = m.input(0).partial_shape[1].get_length()
    m.reshape({0: [-1, cin, H, W]})
    comp = core.compile_model(m, a.device)
    op = comp.output(0)

    t0 = time.time()
    xs, ys, vs = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    for s in range(0, n, a.batch):
        ends = list(range(s, min(s + a.batch, n)))
        inp = []
        for i in ends:
            lo = max(0, i - SEQ + 1)
            seq = [prepped[j] for j in range(lo, i + 1)]
            if len(seq) < SEQ:
                seq = [seq[0]] * (SEQ - len(seq)) + seq
            inp.append(np.concatenate([bg] + [f.transpose(2, 0, 1) for f in seq], 0).astype(np.float32) / 255.)
        res = comp([np.stack(inp)])[op]
        for k, i in enumerate(ends):
            hm = res[k, -1]
            binm = (hm > 0.5).astype(np.uint8)
            if binm.sum() == 0:
                continue
            num, lab, st, cent = cv2.connectedComponentsWithStats(binm, 8)
            if num <= 1:
                continue
            kk = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            bx, by = cent[kk]
            xs[i] = int(x0 + bx * cw / W)
            ys[i] = int(y0 + by * ch / H)
            vs[i] = 1
    dt = time.time() - t0
    print(f'{n} 帧 {dt:.1f}s => {n/dt:.2f} FPS ; 可见率 {vs.mean():.3f} ; ROI {cw}x{ch}')

    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)
    with open(a.out_csv, 'w', newline='', encoding='utf-8') as f:
        wr = csv.writer(f); wr.writerow(['Frame', 'Visibility', 'X', 'Y'])
        for i in range(n):
            wr.writerow([a.start + i, vs[i], xs[i], ys[i]])

    os.makedirs(a.outdir, exist_ok=True)
    vis_idx = [i for i in range(n) if vs[i]]
    picks = [vis_idx[k] for k in np.linspace(0, len(vis_idx) - 1, a.dump).astype(int)] if vis_idx else []
    if picks:
        cap2 = cv2.VideoCapture(a.video)
        for _ in range(a.start):
            cap2.grab()
        pos = {i: (xs[i], ys[i]) for i in picks}
        i = 0
        saved = 0
        while saved < len(picks):
            ok, img = cap2.read()
            if not ok:
                break
            if i in pos:
                px, py = pos[i]
                cv2.circle(img, (px, py), 30, (0, 0, 255), 3)
                cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
                cv2.putText(img, f'f{i}', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                cv2.imwrite(f'{a.outdir}\\roi_{saved}_{i}.jpg', cv2.resize(img, (960, 540)))
                saved += 1
            i += 1
        cap2.release()
    print('dump ->', a.outdir, len(picks))


if __name__ == '__main__':
    main()
