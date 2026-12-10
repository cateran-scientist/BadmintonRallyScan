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
  - 输出 thumbs_<变体>/<帧号>_<追踪号>.jpg，帧号 = round(t × fps)。

2026-12-10 改造（重跑追踪后重建缩略图）：
  - 默认读项目文件夹 `annot.tnproj/pose/` 里的新轨迹，不再写死 `sig/`。
  - 给 --old-track 时，帧号+追踪号同名但框坐标变了的图会自动重裁；框没变的直接留用。
  - --prune 删掉不在新索引里的旧图；--prune-backup 改为移到 bak/（默认，可回退）。
  - 索引 / meta 的 src_bytes、src_n_det、src_n_ids 跟随新轨迹文件。

用法：
  python _t_idlabel_prep.py                       # 只生成索引（干跑）
  python _t_idlabel_prep.py --prune-backup        # 留用没变的、重裁变框的、新增缺的、移走多余的
  python _t_idlabel_prep.py --force               # 全部重裁
  python _t_idlabel_prep.py --index-only          # 只重写 index.json
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2

import _t_paths as TP

TB = TP.PROJ_DIR          # 项目文件夹（--project 决定，默认 annot.tnproj）
ROOT = TP.ROOT
THUMB_H = 64          # 缩略图高度（像素），页面按这个高度等比显示
MX = 0.08             # 左右各外扩 8% 框宽
MY = 0.03             # 上下各外扩 3% 框高
QUALITY = 86


def _first(pat_list, fallback=None):
    for d, pat in pat_list:
        if d.is_dir():
            for p in sorted(d.glob(pat)):
                return p
    return fallback


def bkey(bbox):
    return ','.join('%.6f' % float(x) for x in bbox)


def parse_args(argv):
    opt = dict(project=None, variant='ylp640_256', track=None, video=None, out_dir=None,
               old_track=None, fps=None, prune=False, prune_backup=True,
               force=False, index_only=False, plan_only=False)
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ('--prune', '--prune-backup', '--force', '--index-only', '--plan-only'):
            key = a[2:].replace('-', '_')
            opt[key] = True
            i += 1
        elif a == '--delete':            # 明确要求直接删，不做备份
            opt['prune'] = True
            opt['prune_backup'] = False
            i += 1
        elif a.startswith('--'):
            key = a[2:].replace('-', '_')
            if key not in opt:
                raise SystemExit('未知参数：%s' % a)
            opt[key] = argv[i + 1]
            i += 2
        else:
            raise SystemExit('未知参数：%s' % a)
    return opt


def main():
    opt = parse_args(sys.argv[1:])
    variant = opt['variant']

    src = Path(opt['track']) if opt['track'] else _first(
        [(TB / 'pose', 'pose_tracks_*_%s.json' % variant)])
    if not src or not src.is_file():
        print('项目文件夹里缺轨迹：%s / pose/pose_tracks_*_%s.json' % (TB, variant))
        return 2
    tr = json.load(open(src, encoding='utf-8'))
    video = opt['video'] or tr.get('path') or str(TP.VIDEO)
    fps = float(opt['fps'] or tr.get('fps') or 30.0)
    rows = tr.get('rows') or []
    print('轨迹落盘：%s' % src)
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
    need_set = {(f, tid) for f, lst in need.items() for tid, _bb in lst}
    print('要生成 %d 张（%d 帧有检测）' % (n_want, len(need)))

    out_dir = Path(opt['out_dir']) if opt['out_dir'] else _first(
        [(TB / 'thumbs', 'thumbs_*_%s' % variant)],
        TB / 'thumbs' / ('thumbs_v%s_%s' % (TP.fp8(video), variant)))
    out_dir.mkdir(parents=True, exist_ok=True)
    print('缩略图目录：%s' % out_dir)

    # 旧轨迹：判断「同名图还能不能留」。框坐标完全一样才留，否则重裁。
    old_map = {}
    if opt['old_track']:
        old_p = Path(opt['old_track'])
        if old_p.is_file():
            ot = json.load(open(old_p, encoding='utf-8'))
            for r in ot.get('rows') or []:
                f = int(round(float(r['t']) * fps))
                for d in (r.get('dets') or []):
                    bb = d.get('bbox')
                    if bb and len(bb) >= 4:
                        old_map[(f, int(d['id']))] = bkey(bb)
            print('旧轨迹：%s（%d 个检测）' % (old_p, len(old_map)))
        else:
            print('旧轨迹不存在，全部按「已存在就跳过」处理：%s' % old_p)
    changed = set()
    if old_map:
        for f, lst in need.items():
            for tid, bb in lst:
                if old_map.get((f, tid)) != bkey(bb):
                    changed.add((f, tid))
        print('同名但框变了、需要重裁：%d 张' % len(changed))

    # 先处理多余旧图：不在新索引里的
    existing = {}
    for p in out_dir.glob('*.jpg'):
        try:
            a, b = p.stem.split('_')
            existing[(int(a), int(b))] = p
        except ValueError:
            continue
    extra = [k for k in existing if k not in need_set]
    print('现有 jpg %d 张；不在新索引里的 %d 张' % (len(existing), len(extra)))
    if opt['prune'] and extra:
        bakd = TB / 'bak' / ('thumbs_removed_%s' % time.strftime('%Y%m%d_%H%M%S'))
        if opt['prune_backup']:
            bakd.mkdir(parents=True, exist_ok=True)
        n_del = 0
        for k in extra:
            p = existing[k]
            try:
                if opt['prune_backup']:
                    shutil.move(str(p), str(bakd / p.name))
                else:
                    p.unlink()
                n_del += 1
            except OSError as e:
                print('删图失败 %s：%s' % (p, e))
        print('已移走/删除多余图 %d 张%s'
              % (n_del, ('，备份在 %s' % bakd) if opt['prune_backup'] else ''))
    elif extra:
        print('（加 --prune 才会移走多余图）')

    # 计划核对：留用 / 重裁 / 新增，先算清楚再动图
    keep = [k for k in need_set if k in existing and k not in changed
            and existing[k].stat().st_size > 300]
    recrop = [k for k in need_set if k in existing and
              (k in changed or existing[k].stat().st_size <= 300)]
    new = [k for k in need_set if k not in existing]
    print('计划：留用 %d / 重裁 %d / 新增 %d / 移走 %d'
          % (len(keep), len(recrop), len(new), len(extra)))
    if opt['plan_only']:
        return 0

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
    if opt['index_only']:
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
            if (dst.is_file() and dst.stat().st_size > 300 and not opt['force']
                    and (fi, tid) not in changed):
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
          % (made, skipped, bad, len(list(out_dir.glob('*.jpg'))), time.time() - t0))
    print('输出目录：%s' % out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
