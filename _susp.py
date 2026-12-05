"""导出「像击球但远处」的可疑候选的画面帧，做决定性核对。

关键：如果这些事件画面上真有人在挥拍 → 它们是漏标的真击球（标注不全）；
如果画面上没人挥拍 → 是真的干扰，纯音频必须学会排除。
"""
import json
import os
import subprocess
import numpy as np

FF = 'P:/tools/ffmpeg/ffmpeg-9.1-essentials_build/bin/ffmpeg.exe'
SR = 48000

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < 175.0]

z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; DUR = z['dur']; SHP = z['sharp']; DEC = z['decay']
distA = z['distA']

body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True

# 可疑：远处(>1.2s) + 峰值>=0.07 + dur 12~40ms + sharp>=1.1  → 波形像击球
susp = np.flatnonzero((~body) & (distA > 1.2) & (LEVEL >= 0.07) &
                      (DUR >= 12) & (DUR <= 45) & (SHP >= 1.1))
# 合并 0.3s 内
kept = []
for i in susp:
    if kept and TP[i] - TP[kept[-1]] < 0.30:
        continue
    kept.append(i)
kept = np.array(kept)
print('「像击球但远处」的可疑事件 %d 个:' % len(kept))
for i in kept:
    print('  t=%7.2f  峰值%.3f dur%5.1fms decay%5.1fms sharp%5.2f  距最近人标击球 %.1fs'
          % (TP[i], LEVEL[i], DUR[i], DEC[i], SHP[i], distA[i]))

os.makedirs('sig/susp', exist_ok=True)
x = np.load('sig/clean48_175s.npy')
for k, i in enumerate(kept):
    t = float(TP[i])
    s = max(0, t - 0.45)
    out = 'sig/susp/S%02d_t%07.2f.png' % (k, t)
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.2f' % s,
                    '-t', '0.9', '-i', 'annot.mp4', '-vf', 'fps=10,scale=480:270,tile=3x3',
                    '-frames:v', '1', '-y', out], check=False)
    a = int(max(0, (t - 0.15) * SR)); b = int(min(len(x), (t + 0.35) * SR))
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-f', 'f32le', '-ar', str(SR),
                    '-ac', '1', '-i', 'pipe:0', '-y', 'sig/susp/S%02d_t%07.2f.wav' % (k, t)],
                   input=x[a:b].tobytes(), check=False)
print('已导出 %d 组画面帧 + 音频到 sig/susp/' % len(kept))

# 对照组：4 个人标真击球
for k, t in enumerate([8.02, 9.87, 11.42, 42.69]):
    s = max(0, t - 0.45)
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.2f' % s,
                    '-t', '0.9', '-i', 'annot.mp4', '-vf', 'fps=10,scale=480:270,tile=3x3',
                    '-frames:v', '1', '-y', 'sig/susp/R%02d_t%07.2f.png' % (k, t)], check=False)
print('对照组 4 组已导出')
