import sys, csv, cv2, numpy as np
video, csvp, outdir, start = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
rows = list(csv.DictReader(open(csvp)))
vis = [(i, int(r['X']), int(r['Y'])) for i, r in enumerate(rows) if int(r['Visibility']) == 1]
print('可见帧数', len(vis))
cap = cv2.VideoCapture(video)
idxs = [vis[k][0] for k in np.linspace(0, len(vis) - 1, 6).astype(int)]
want = set(idxs)
i = 0
saved = 0
while saved < 6:
    ok, f = cap.read()
    if not ok:
        break
    if i in want:
        fr = vis[i - start] if i >= start else None
        r = rows[i] if i < len(rows) else None
        if r:
            x, y = int(r['X']), int(r['Y'])
            cv2.circle(f, (x, y), 30, (0, 0, 255), 3)
            cv2.putText(f, f'f{i}', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        fn = f'{outdir}\\chk_{saved}_{i}.jpg'
        cv2.imwrite(fn, cv2.resize(f, (960, 540)))
        print('save', fn)
        saved += 1
    i += 1
cap.release()
