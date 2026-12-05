"""导出「远处强干扰」样本的画面帧 + 音频片段，人工核对它们到底是什么。

这些事件波形上跟击球几乎一样，如果它们其实是邻场击球，
那「纯音频」方案在这段视频上就不可能达到用户要的可信度。
"""
import json
import os
import subprocess
import numpy as np

SR = 48000
CLEAN_END = 175.0
FF = 'P:/tools/ffmpeg/ffmpeg-9.1-essentials_build/bin/ffmpeg.exe'

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]
L = np.array(sorted(float(x) for x in d.get('landings') or []))
L = L[L < CLEAN_END]

w = np.load('sig/wavefeat.npz')
TT, PKV, DEC, DUR = w['t'], w['peakv'], w['decay'], w['dur']
dist = np.array([np.min(np.abs(A - t)) if len(A) else 9.9 for t in TT])
dl = np.array([np.min(np.abs(L - t)) if len(L) else 9.9 for t in TT])

# 远处强干扰：>1.2s 无击球 且 峰值>0.05
far = np.flatnonzero((dist > 1.2) & (PKV > 0.05))
# 去重：同一事件 0.3s 内的算一个
kept = []
for i in far:
    if kept and TT[i] - TT[kept[-1]] < 0.30:
        continue
    kept.append(i)
kept = np.array(kept)
print('远处强干扰事件（去重后）%d 个' % len(kept))
for i in kept:
    print('  t=%7.2f 峰值%.3f 衰减%5.1fms 持续%6.1fms 峰前后%5.2f 距球落%5.1fs'
          % (TT[i], PKV[i], DEC[i], DUR[i], w['sharp'][i], dl[i]))

os.makedirs('sig/far', exist_ok=True)
# 导音频片段
x = np.load('sig/clean48_175s.npy')
for k, i in enumerate(kept):
    t = float(TT[i])
    a = int(max(0, (t - 0.15) * SR)); b = int(min(len(x), (t + 0.35) * SR))
    seg = x[a:b]
    out = 'sig/far/FAR_%02d_t%07.2f.wav' % (k, t)
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-f', 'f32le',
                    '-ar', str(SR), '-ac', '1', '-i', 'pipe:0', '-y', out],
                   input=seg.tobytes(), check=False)

# 导画面帧（3x3 九宫格）
for k, i in enumerate(kept[:16]):
    t = float(TT[i])
    s = max(0, t - 0.45)
    out = 'sig/far/FAR_%02d_t%07.2f.png' % (k, t)
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.2f' % s,
                    '-t', '0.9', '-i', 'annot.mp4', '-vf', 'fps=10,scale=320:180,tile=3x3',
                    '-frames:v', '1', '-y', out], check=False)
print('\n已导出 %d 个音频片段 + %d 组画面帧到 sig/far/' % (len(kept), min(16, len(kept))))

# 也导几个真击球做对照
for k, t in enumerate([8.02, 9.87, 11.42, 42.69]):
    s = max(0, t - 0.45)
    subprocess.run([FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.2f' % s,
                    '-t', '0.9', '-i', 'annot.mp4', '-vf', 'fps=10,scale=320:180,tile=3x3',
                    '-frames:v', '1', '-y', 'sig/far/HIT_%02d_t%07.2f.png' % (k, t)], check=False)
print('已导出 4 组真击球对照帧')
