# -*- coding: utf-8 -*-
"""给 45 号那套补缩略图，并抽查「45 号独有」的图内容是否真的按 45 号框裁的。

背景：sig/idlabel_ylp640_256/ 里混着两版图（02:05 的 45 号版 + 17:09 的 30 号版），
文件名都是 <帧>_<号>.jpg，两版号帧重合的 2,380 张里，后写的 30 号版把 45 号版盖掉了。
其中 556 张的框位置两版不同 ⇒ 这 556 张现在的内容是 30 号的框，45 号那套缺这 556 张。

本脚本：
  1. 只补这 556 张，输出到备份目录的新子目录，绝不碰 sig/ 下的任何文件。
  2. 随机抽 20 张「45 号独有」的图，重新裁一遍与现有文件逐像素比较，
     确认剩下那 16,266 张孤儿图确实是按 45 号框裁的。
规格与 _t_idlabel_prep.py 完全一致：高度 64、左右外扩 8%、上下外扩 3%、JPEG 质量 86。
"""
import json
import os
import random
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path('P:/tracknet')
SIG = ROOT / 'sig'
BK = Path(r'P:\guoxi\SynologyDrive\Desktop\人物标记')
THUMB_H = 64
MX = 0.08
MY = 0.03
QUALITY = 86


def load(p):
    j = json.load(open(p, encoding='utf-8'))
    fps = float(j.get('fps') or 30.0)
    m = {}
    for r in (j.get('rows') or []):
        f = int(round(float(r['t']) * fps))
        for d in (r.get('dets') or []):
            bb = d.get('bbox')
            if bb and len(bb) >= 4:
                m[(int(d['id']), f)] = [float(x) for x in bb[:4]]
    return m, j, fps


def write_jpg(path, img):
    """Windows 上 cv2.imwrite 写不了非 ASCII 路径，改成 imencode + 二进制写。"""
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        return False
    with open(str(path), 'wb') as f:
        f.write(buf.tobytes())
    return os.path.isfile(str(path))


def read_jpg(path):
    try:
        with open(str(path), 'rb') as f:
            buf = np.frombuffer(f.read(), dtype=np.uint8)
    except OSError:
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    t45, j45, fps = load(SIG / 'pose_tracks_ylp640_256.json.bak_20261209')
    t30, _j30, _f = load(SIG / 'pose_tracks_ylp640_256.json')
    common = set(t45) & set(t30)
    diff = sorted(k for k in common
                  if max(abs(a - b) for a, b in zip(t45[k], t30[k])) > 1e-9)
    only45 = sorted(set(t45) - set(t30))
    print('45 号框=%d  30 号框=%d  重合=%d  其中框不同=%d  45 号独有=%d'
          % (len(t45), len(t30), len(common), len(diff), len(only45)))

    random.seed(7)
    probe = random.sample(only45, 20)

    out = BK / '缩略图' / ('45号补图_%d张' % len(diff))
    if out.exists():
        print('输出目录已存在，为防覆盖请先处理：%s' % out)
        return 1
    out.mkdir(parents=True)

    need = {}
    for tid, f in diff:
        need.setdefault(f, []).append((tid, t45[(tid, f)], 'fix'))
    for tid, f in probe:
        need.setdefault(f, []).append((tid, t45[(tid, f)], 'probe'))

    video = j45.get('path') or str(ROOT / 'annot.mp4')
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print('打不开视频：%s' % video)
        return 2
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    print('视频 %s  %d×%d  fps %.1f' % (video, vw, vh, fps))

    src_dir = SIG / 'idlabel_ylp640_256'
    max_f = max(need)
    made = probe_ok = probe_bad = bad = 0
    t0 = time.time()
    fi = -1
    while fi < max_f:
        fi += 1
        if not cap.grab():
            break
        if fi not in need:
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            bad += len(need[fi])
            continue
        for tid, bb, kind in need[fi]:
            x1, y1, x2, y2 = bb
            if x2 <= x1 or y2 <= y1:
                bad += 1
                continue
            w, h = (x2 - x1), (y2 - y1)
            px1 = int(round((x1 - w * MX) * vw))
            px2 = int(round((x2 + w * MX) * vw))
            py1 = int(round((y1 - h * MY) * vh))
            py2 = int(round((y2 + h * MY) * vh))
            px1 = max(0, min(vw - 2, px1)); px2 = max(px1 + 2, min(vw, px2))
            py1 = max(0, min(vh - 2, py1)); py2 = max(py1 + 2, min(vh, py2))
            crop = frame[py1:py2, px1:px2]
            if crop.size == 0:
                bad += 1
                continue
            ch, cw = crop.shape[:2]
            tw = max(6, int(round(cw * THUMB_H / float(ch))))
            small = cv2.resize(crop, (tw, THUMB_H), interpolation=cv2.INTER_AREA)
            name = '%d_%d.jpg' % (fi, tid)
            if kind == 'fix':
                if not write_jpg(out / name, small):
                    bad += 1
                    continue
                made += 1
            else:
                tmp = out / ('_probe_' + name)
                write_jpg(tmp, small)
                a = read_jpg(tmp)
                b = read_jpg(src_dir / name)
                if a is not None and b is not None and a.shape == b.shape and \
                        int((a != b).sum()) == 0:
                    probe_ok += 1
                else:
                    probe_bad += 1
                    print('  抽查不一致：%s  新裁=%s  现有=%s'
                          % (name, None if a is None else a.shape, None if b is None else b.shape))
                if os.path.isfile(str(tmp)):
                    os.remove(str(tmp))
    cap.release()

    print('\n补图完成：%d 张，异常 %d，用时 %.0f s' % (made, bad, time.time() - t0))
    print('抽查 20 张「45 号独有」：一致 %d，不一致 %d' % (probe_ok, probe_bad))
    print('输出目录：%s' % out)

    note = []
    note.append('# 45 号缩略图补图')
    note.append('')
    note.append('生成时间：%s' % time.strftime('%Y-%m-%d %H:%M:%S'))
    note.append('')
    note.append('- 补图 %d 张，来源视频 `%s`。' % (made, video))
    note.append('- 规格：高度 64、左右外扩 8%、上下外扩 3%、JPEG 质量 86，')
    note.append('  与 `_t_idlabel_prep.py` 完全一致。')
    note.append('- 文件名 `<帧号>_<追踪号>.jpg`，与原目录同名。')
    note.append('- 恢复 45 号现场时，把这 %d 张盖回 `sig/idlabel_ylp640_256/` 即可。' % made)
    note.append('')
    note.append('## 为什么需要补')
    note.append('')
    note.append('- 两版编号重合的 2,380 个「号 + 帧」里，有 %d 个的框位置不同。' % len(diff))
    note.append('- 后写的 30 号版把这 %d 张盖掉了，现在目录里这 %d 张是 30 号的框。' % (len(diff), len(diff)))
    note.append('- 其余 16,266 张是 45 号独有，抽查 20 张：一致 %d，不一致 %d。'
                % (probe_ok, probe_bad))
    (out / '说明.md').write_text('\n'.join(note) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
