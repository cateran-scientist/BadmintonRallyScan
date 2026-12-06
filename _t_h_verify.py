import json, math
d = json.load(open('app_state.json', encoding='utf-8'))
k = next(x for x in d if x.lower().endswith('annot.mp4'))
court = d[k]['court']['lines']


def by(t):
    for l in court:
        if l['type'] == t:
            return l


def inter(a, b):
    x1, y1 = a['p1']; x2, y2 = a['p2']; x3, y3 = b['p1']; x4, y4 = b['p2']
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return [px, py]


L, R, N = by('left'), by('right'), by('net')
NL, NR = inter(N, L), inter(N, R)
NB, FB = by('near'), by('far')
nBL, nBR = inter(NB, L), inter(NB, R)
fBL, fBR = inter(FB, L), inter(FB, R)
hi = json.load(open('_t_hi.json')); Hg = hi['Hg']; SC = hi['SC']


def gmap_px(x, y):
    a, b, c = Hg[0]; dd, e, f = Hg[1]; g, h, i = Hg[2]
    z = g * x + h * y + i
    return ((a * x + b * y + c) / z) * SC[0], ((dd * x + e * y + f) / z) * SC[1]


def gmap_norm(nx, ny):
    return gmap_px(nx * 640, ny * 360)


print('四角 -> 地面米制（应约 0/6.1 × 0/13.4）')
for name, p in [('nearL', nBL), ('nearR', nBR), ('farR', fBR), ('farL', fBL), ('netL', NL), ('netR', NR)]:
    print('  %-5s 归一化 %s -> 地面 %s' % (name, [round(v, 4) for v in p], tuple(round(v, 3) for v in gmap_norm(*p))))
print()
for t, (fx, fy) in [('0:00.57', (401.0, 248.5)), ('0:00.60', (400.6, 250.7)),
                    ('0:00.63', (399.2, 246.4)), ('0:00.73', (395.5, 246.2))]:
    print('%s 脚点像素 (%.1f, %.1f) -> 地面 %s' % (t, fx, fy, tuple(round(v, 3) for v in gmap_px(fx, fy))))
print()
for y in (240, 246, 250, 255):
    a = gmap_px(400, y); bx = gmap_px(401, y); byy = gmap_px(400, y + 1)
    print('脚点 y=%d px 处：1 px 横向 %.3f m，纵向 %.3f m' % (y, math.hypot(bx[0] - a[0], bx[1] - a[1]),
                                                          math.hypot(byy[0] - a[0], byy[1] - a[1])))
