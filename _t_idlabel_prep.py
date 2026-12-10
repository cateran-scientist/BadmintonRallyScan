"""身份标注：预生成每个人形框的缩略图（离线、只读，不碰 app_state / 人标）。

用途：给「身份标注」面板铺轨道用。一条追踪轨迹 = 一串人形框，用户逐格认人。
本脚本把每个「人-帧」按框从原始 1080p 画面裁出来，统一缩到固定高度，落成 JPEG。

为什么要预生成而不是页面端按需抽帧：
  /api/thumb 走 ffmpeg 随机 seek，一格一次（缓存前），18642 个框 = 18642 次 seek，
  硬盘上要跑一个多小时。这里一次顺带解码到底，把 18642 张全裁出来只要几分钟，
  之后页面只是 <img src>，零延迟。

口径（写死，别改）：
  - 取像素用原始 1920×1080（不是 640×360 推理分辨率）——远端 41 px 的框在 640 上认不出人。
  - bbox 是 pose_tracks 落盘里的归一化 [x1,y1,x2,y2]，乘上原片宽高即可。
  - 统一高度 64 px（按框比例缩，不拉伸），外扩 8% 宽 / 3% 高，免得裁掉鞋和手。
  - 输出 sig/idlabel_<变体>/<帧号>_<追踪号>.jpg，帧号 = round(t × fps)。

用法：venv\\Scripts\\python.exe _t_idlabel_prep.py [--variant ylp640_256] [--force]
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path('P:/tracknet')
THUMB_H = 64          # 缩略图高度（像素），页面按这个高度等比显示
MX = 0.08             # 左右各外扩 8% 框宽
MY = 0.03             # 上下各外扩 3% 框高
QUALITY = 86


def main():
    argv = sys.argv[1:]
    variant = 'ylp640_256'
    if '--variant' in argv:
        variant = argv[argv.index('--variant') + 1]
    force = '--force' in argv

    src = ROOT / 'sig' / ('pose_tracks_%s.json' % variant)
    if not src.is_file():
        print('缺轨迹落盘文件：%s' % src)
        return 2
    tr = json.load(open(src, encoding='utf-8'))
    video = tr.get('path') or str(ROOT / 'annot.mp4')
    fps = float(tr.get('fps') or 30.0)
    rows = tr.get('rows') or []
    print('轨迹落盘：%s' % src.name)
    print('视频：%s' % video)
    print('帧：%d / 检测：%d / 追踪号：%d / fps %.1f'
          % (len(rows), tr.get('n_det') or 0, tr.get('n_ids') or 0, fps))

    # 帧号 -> [(追踪号, bbox4)]；bbox 是归一化 x1,y1,x2,y2
    need = {}
    for r in rows:
        f = int(round(float(r['t']) * fps))
        lst = [(int(d['id']), d['bbox']) for d in (r.get('dets') or [])
               if d.get('bbox') and len(d['bbox']) >= 4]
        if lst:
            need[f] = lst
    n_want = sum(len(v) for v in need.values())
    print('要生成 %d 张（%d 帧有检测）' % (n_want, len(need)))

    out_dir = ROOT / 'sig' / ('idlabel_%s' % variant)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 给页面用的轻量索引：只列「每个追踪号有哪些帧」，页面上 t = f / fps。
    # 不直接让页面读 pose_tracks_*.json —— 那个 10.6 MB，里面 17 个关键点占大头，
    # 标注面板一个都用不上；而且索引跟图上文件名同源，不会出现「号对不上图」。
    tracks = {}
    for f in sorted(need):
        for tid, _bb in need[f]:
            tracks.setdefault(str(tid), []).append(f)
    # ★ 指纹：把「这批图是从哪一版轨迹落盘裁的」写进索引。
    #   2026-12-09 踩过的坑：另一会话重跑 640+256 后 pose_tracks 被覆盖（45 号 → 40 号），
    #   索引和 18642 张图还是旧版的，页面却拿新版的号去配画面 → 缩略图和叠加层完全对不上。
    #   页面加载时会拿这几个字段和当前文件比，不一致就直接报警，不许静默失配。
    st = src.stat()
    fp = dict(src_n_det=int(tr.get('n_det') or 0), src_n_ids=int(tr.get('n_ids') or 0),
              src_bytes=int(st.st_size), src_mtime=int(st.st_mtime))
    index = dict(schema=2, variant=variant, fps=fps, h=THUMB_H, mx=MX, my=MY,
                 n_ids=len(tracks), n_frames=sum(len(v) for v in tracks.values()),
                 generated=time.strftime('%Y-%m-%d %H:%M:%S'),
                 source=src.name, tracks=tracks, **fp)
    idx_path = out_dir / 'index.json'
    tmp = idx_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(index, ensure_ascii=False, separators=(',', ':')),
                   encoding='utf-8')
    os.replace(tmp, idx_path)
    back = json.load(open(idx_path, encoding='utf-8'))   # 回读断言：不信只写不读
    assert back['n_ids'] == len(tracks) and len(back['tracks']) == len(tracks), '索引回读不一致'
    print('索引：%s（%d 号 / %d 帧，%.1f KB）'
          % (idx_path.name, len(tracks), index['n_frames'], idx_path.stat().st_size / 1024.0))
    if '--index-only' in argv:
        return 0

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        print('打不开视频：%s' % video)
        return 2
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    print('原片分辨率 %d×%d' % (vw, vh))

    max_f = max(need) if need else -1
    made = skipped = bad = 0
    t0 = time.time()
    fi = -1
    while True:
        fi += 1
        if fi > max_f:
            break
        ok = cap.grab()              # 只推进，不解码
        if not ok:
            break
        if fi not in need:
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            bad += 1
            continue
        for tid, bb in need[fi]:
            dst = out_dir / ('%d_%d.jpg' % (fi, tid))
            if dst.is_file() and dst.stat().st_size > 300 and not force:
                skipped += 1
                continue
            x1, y1, x2, y2 = [float(v) for v in bb[:4]]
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
            if not cv2.imwrite(str(dst), small, [cv2.IMWRITE_JPEG_QUALITY, QUALITY]):
                bad += 1
                continue
            made += 1
        if fi % 500 == 0:
            el = time.time() - t0
            print('  帧 %d / 出图 %d / 跳过 %d / %.0f s' % (fi, made, skipped, el))
    cap.release()

    meta = dict(schema=2, variant=variant, fps=fps, h=THUMB_H, mx=MX, my=MY,
                vw=vw, vh=vh, n_files=made + skipped, n_new=made, n_bad=bad,
                generated=time.strftime('%Y-%m-%d %H:%M:%S'),
                source=src.name, video=os.path.basename(video), **fp)
    (out_dir / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                       encoding='utf-8')

    # 回读断言：不相信 imwrite 的返回值，抽查 3 张确实能读回来
    probes = sorted(out_dir.glob('*.jpg'))[:3]
    for p in probes:
        im = cv2.imread(str(p))
        if im is None or im.shape[0] != THUMB_H:
            print('回读失败：%s' % p)
            return 1
    print('完成：新生成 %d / 已存在跳过 %d / 异常 %d，共 %d 张，用时 %.0f s'
          % (made, skipped, bad, made + skipped, time.time() - t0))
    print('输出目录：%s' % out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
