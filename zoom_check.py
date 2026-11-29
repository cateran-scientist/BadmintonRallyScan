import csv, cv2, numpy as np, sys
video, csvp, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = list(csv.DictReader(open(csvp)))
vis = [r for r in rows if int(r['Visibility']) == 1]
print('vis frames', len(vis))
cap = cv2.VideoCapture(video)
tiles = []
k = 0
want = {int(r['Frame']) for r in vis}
idx = sorted(want)
picks = [idx[int(i)] for i in np.linspace(0, len(idx) - 1, 12)]
pos = {int(r['Frame']): (int(r['X']), int(r['Y'])) for r in vis}
i = 0
while len(tiles) < 12:
    ok, f = cap.read()
    if not ok:
        break
    if i in pos and i in picks:
        x, y = pos[i]
        patch = f[max(0, y - 60):y + 60, max(0, x - 80):x + 80]
        patch = cv2.resize(patch, (200, 150))
        cv2.putText(patch, str(i), (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(patch)
    i += 1
if tiles:
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows_img = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(out, np.vstack(rows_img))
    print('saved', out, len(tiles))
