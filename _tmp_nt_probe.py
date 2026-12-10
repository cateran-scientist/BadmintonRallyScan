# -*- coding: utf-8 -*-
"""只读探针：57.6~57.93 那 11 个「躯干算不出」的框，脚点会落在哪、离张华原轨迹多远。"""
import json, math

D = json.load(open('P:/tracknet/pose_exp_results.json', encoding='utf-8'))
GT = json.load(open('P:/tracknet/_t_gt.json', encoding='utf-8'))
TR = json.load(open('P:/tracknet/sig/pose_tracks_ylp640_256.json', encoding='utf-8'))
HI = json.load(open('P:/tracknet/_t_hi.json', encoding='utf-8'))
W, H = 640, 360
names = GT['names']
rows = D['people']['ylp640_256']
key = lambda b: ','.join('%.6f' % x for x in b)
gts = [{key(d['bbox']): d['who'] for d in L} for L in GT['frames']]


def applyH(M, x, y):
    d = M[2][0] * x + M[2][1] * y + M[2][2]
    if not d:
        return None
    return ((M[0][0] * x + M[0][1] * y + M[0][2]) / d,
            (M[1][0] * x + M[1][1] * y + M[1][2]) / d)


def to_court(ix, iy):
    q = applyH(HI['Hg'], ix * W, iy * H)
    if not q:
        return None
    return (q[0] * HI['SC'][0], q[1] * HI['SC'][1])


def torso(p):
    k = p['kpts']
    if not k or len(k) < 17:
        return None
    if any(k[i][2] < 0.4 for i in (5, 6, 11, 12)):
        return None
    sh = ((k[5][0] + k[6][0]) / 2 * W, (k[5][1] + k[6][1]) / 2 * H)
    hp = ((k[11][0] + k[12][0]) / 2 * W, (k[11][1] + k[12][1]) / 2 * H)
    L = math.hypot(sh[0] - hp[0], sh[1] - hp[1])
    return (sh, hp, L) if L > 3 else None


def foot(p):
    b, k = p['bbox'], p['kpts']
    tx = (b[0] + b[2]) / 2
    xs = [k[i][0] for i in (5, 6, 11, 12) if k[i][2] >= 0.2]
    if len(xs) >= 2:
        tx = sum(xs) / len(xs)
    ank = k[15][2] >= 0.2 and k[16][2] >= 0.2
    if ank:
        a = abs(k[15][1] - k[16][1]) / 2
        return tx, b[3] - a, 'ankle'
    t = torso(p)
    if t:
        return tx, (t[0][1] + 2.83 * t[2]) / H, 'est'
    return tx, b[3], 'box'


# 当前轨迹：每帧 bbox -> id
tid = []
for r in TR['rows']:
    m = {}
    for d in r['dets']:
        m[key(d['bbox'])] = d['id']
    tid.append(m)

# 张华在 57.30~57.57 的轨迹号与最后位置
print('=== 57.30~57.60 张华的框 ===')
last = None
for f in range(1719, 1729):
    for p in rows[f][1]:
        w = gts[f].get(key(p['bbox']))
        if w is not None and w >= 0 and names[w] == '张华':
            fp = foot(p)
            q = to_court(fp[0], fp[1])
            i = tid[f].get(key(p['bbox']))
            print('  %.2fs bbox_h=%.0fpx score=%.2f id=%s foot=%s q=(%.2f,%.2f)' %
                  (f / 30, (p['bbox'][3] - p['bbox'][1]) * H, p['score'], i, fp[2],
                   q[0] if q else -99, q[1] if q else -99))
            last = (q, i, f)
print('  最后位置', last)

print('\n=== 57.60~57.93 躯干算不出的框（候选保留）===')
for f in range(1728, 1739):
    for p in rows[f][1]:
        if torso(p):
            continue
        w = gts[f].get(key(p['bbox']))
        fp = foot(p)
        q = to_court(fp[0], fp[1])
        b = p['bbox']
        print('  %.2fs h=%.0fpx score=%.2f 标注=%s 踝conf=%.2f/%.2f 脚点源=%s y=%.3f q=(%s)' %
              (f / 30, (b[3] - b[1]) * H, p['score'],
               names[w] if w is not None and w >= 0 else ('未标' if w is None else '未归人'),
               p['kpts'][15][2], p['kpts'][16][2], fp[2], fp[1],
               '%.2f,%.2f' % q if q else 'None'))
        # 同帧其他框
        for q2 in rows[f][1]:
            if q2 is p:
                continue
            w2 = gts[f].get(key(q2['bbox']))
            fq = foot(q2)
            qq = to_court(fq[0], fq[1])
            print('      同帧 h=%.0f sc=%.2f 标注=%s 脚点=%s q=(%s)' %
                  ((q2['bbox'][3] - q2['bbox'][1]) * H, q2['score'],
                   names[w2] if w2 is not None and w2 >= 0 else ('未标' if w2 is None else '未归人'),
                   fq[2], '%.2f,%.2f' % qq if qq else 'None'))
