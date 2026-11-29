# -*- coding: utf-8 -*-
"""抽帧拼图：判断某个时刻是否真的在打球"""
import subprocess
import sys
import cv2
import numpy as np

FF = r'P:\tools\ffmpeg\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe'
VID = r'P:\tracknet\annot.mp4'


def sheet(a, n=8, step=0.4, out='sig/sheet.jpg'):
    frames = []
    for i in range(n):
        t = a + i * step
        cmd = [FF, '-hide_banner', '-loglevel', 'error', '-ss', '%.3f' % t,
               '-i', VID, '-frames:v', '1', '-vf', 'scale=480:-2', '-f', 'image2pipe',
               '-vcodec', 'mjpeg', '-']
        p = subprocess.run(cmd, capture_output=True)
        img = cv2.imdecode(np.frombuffer(p.stdout, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.putText(img, '%.1f' % t, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        frames.append(img)
    rows = [np.hstack(frames[i:i + 4]) for i in range(0, len(frames), 4)]
    cv2.imwrite(out, np.vstack(rows))
    print(out, 'frames', len(frames))


if __name__ == '__main__':
    a = float(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else 'sig/sheet.jpg'
    sheet(a, out=out)
