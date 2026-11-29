# -*- coding: utf-8 -*-
"""全片立体声 RMS 包络 + 每个击球点的响度"""
import subprocess

import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = r'P:\tracknet\annot.mp4'
HZ, HOP = 16000, 160


def main():
    cmd = [FF, '-hide_banner', '-loglevel', 'error', '-i', VID, '-vn', '-ac', '1',
           '-ar', str(HZ), '-f', 's16le', '-']
    p = subprocess.run(cmd, capture_output=True)
    x = np.frombuffer(p.stdout, dtype='<i2').astype(np.float32) / 32768.0
    n = len(x) // HOP
    x = x[:n * HOP].reshape(n, HOP)
    rms = np.sqrt((x ** 2).mean(1))
    np.save('sig/audio_rms.npy', rms.astype(np.float32))
    print('rms frames', n, 'dur %.1fs' % (n * HOP / HZ))
    # 峰值包络（每 10ms 窗口取 30ms 内的最大值）
    k = 3
    peak = np.array([rms[max(0, i - k):i + k + 1].max() for i in range(n)], np.float32)
    np.save('sig/audio_peak.npy', peak)


if __name__ == '__main__':
    main()
