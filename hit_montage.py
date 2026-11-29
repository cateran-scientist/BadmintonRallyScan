import csv, os, sys, cv2, numpy as np
csvf, vid, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
t0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
rows = list(csv.DictReader(open(csvf)))
hit_times = [float(t) for r in rows for t in r['hit_times'].split('|')]
frames = sorted(set(int(round((t - t0) * 30)) for t in hit_times))
cap = cv2.VideoCapture(vid)
os.makedirs(outdir, exist_ok=True)
tiles, labels = [], []
for t, fi in zip(sorted(set(round(t,1) for t in hit_times)), frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, fi))
    ok, fr = cap.read()
    if not ok: break
    sm = cv2.resize(fr, (480, 270))
    cv2.putText(sm, f'{t:.1f}s', (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    tiles.append(sm)
if tiles:
    while len(tiles) % 4: tiles.append(np.zeros((270, 480, 3), np.uint8))
    cv2.imwrite(os.path.join(outdir, 'hits_montage.jpg'),
                np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))
print('frames', len(tiles))
