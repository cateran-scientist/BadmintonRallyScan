# -*- coding: utf-8 -*-
"""击球瞬间的运动空间分布：16x9 网格能量图（人工拍 vs 随机时刻）
只算前 240s（人工标注区间），10fps，与原检测器同参数。
输出：sig/hit_grid.npz + 控制台热力图
"""
import json
import subprocess
import numpy as np
import cv2

FFMPEG = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VIDEO = 'annot.mp4'
FPS, W, H = 10.0, 640, 360
LAG, THR = 3, 20
T1 = 240.0
GX, GY = 16, 9

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
hits = np.array(sorted(st[KEY]['hits']))

cmd = [FFMPEG, '-hide_banner', '-loglevel', 'error', '-ss', '0', '-t', '%.1f' % T1,
       '-i', VIDEO, '-vf', 'fps=%g,scale=%d:%d' % (FPS, W, H), '-pix_fmt', 'gray',
       '-f', 'rawvideo', '-']
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
fsz = W * H
buf = []
grids = np.zeros((int(T1 * FPS), GY * GX), np.float32)
means = []
i = 0
while True:
    raw = p.stdout.read(fsz)
    if len(raw) < fsz:
        break
    fr = np.frombuffer(raw, np.uint8).reshape(H, W)
    mi = float(fr.mean())
    means.append(mi)
    if len(means) > 300:
        means.pop(0)
    buf.append((fr.copy(), mi))
    if len(buf) > LAG:
        old, om = buf.pop(0)
        med = float(np.median(means))
        cur = cv2.convertScaleAbs(fr, alpha=med / max(1.0, mi))
        oldc = cv2.convertScaleAbs(old, alpha=med / max(1.0, om))
        d = cv2.absdiff(cur, oldc)
        m = (d > THR).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        g = m.reshape(GY, H // GY, GX, W // GX).sum(axis=(1, 3)).ravel()
        if i < len(grids):
            grids[i] = g / (H // GY * W // GX)   # 每格面积占比
        i += 1
p.stdout.close()
p.wait()
print('frames', i)

mt = np.arange(i) / FPS


def win(t, a=-0.2, b=0.6):
    i0 = max(0, int(np.searchsorted(mt, t + a)))
    i1 = min(i, int(np.searchsorted(mt, t + b, side='right')))
    if i1 <= i0:
        return None
    return grids[i0:i1].sum(axis=0)


def heat(v):
    v = np.asarray(v, float)
    if v.sum() <= 0:
        return v.reshape(GY, GX)
    return (v / v.sum()).reshape(GY, GX)


Hg = np.array([heat(win(h)) for h in hits if win(h) is not None and win(h).sum() > 0])
print('可用击球窗口', len(Hg))

rng = np.random.default_rng(2)
cand = np.array([t for t in np.arange(3, T1 - 2, 1.0) if np.min(np.abs(hits - t)) > 2.0])
print('随机候选', len(cand))
rand = []
for t in rng.choice(cand, min(300, len(cand)), replace=False):
    w = win(t)
    if w is not None and w.sum() > 0:
        rand.append(heat(w))
Hg_r = np.array(rand)

Mh = Hg.mean(axis=0)
Mr = Hg_r.mean(axis=0)
chars = ' .:-=+*#%@'


def show(M, title):
    print('\n' + title + '（每行 9 格，从画面上到下；每格 16 列）')
    mm = M / M.max()
    for r in range(GY):
        print('  ' + ''.join(chars[min(9, int(v * 9.99))] * 2 for v in mm[r]))


show(Mh, '人工击球 ±(-0.2,+0.6)s 平均运动分布')
show(Mr, '随机时刻平均运动分布')


def concen(M):
    v = np.sort(M.ravel())[::-1]
    return v[:3].sum(), -np.sum(M[M > 0] * np.log(M[M > 0])) / np.log(GX * GY)


for name, M in (('击球', Mh), ('随机', Mr)):
    top3, ent = concen(M)
    print('%s: 前3格占比 %.2f，归一化熵 %.2f' % (name, top3, ent))

# 近场区域（y>=0.635）内的能量占比
rows_near = int(np.floor(0.635 * GY))
print('近场(y>=0.635, 行 %d-%d) 能量占比：击球 %.2f / 随机 %.2f' %
      (rows_near, GY - 1, Mh[rows_near:].sum(), Mr[rows_near:].sum()))
# 左右半场
print('左半(x<0.5) 能量占比：击球 %.2f / 随机 %.2f' % (Mh[:, :GX // 2].sum(), Mr[:, :GX // 2].sum()))

np.savez('sig/hit_grid.npz', hit=Hg, rnd=Hg_r, grid=(GY, GX))
print('saved sig/hit_grid.npz')
