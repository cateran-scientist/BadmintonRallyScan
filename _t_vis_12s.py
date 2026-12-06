# -*- coding: utf-8 -*-
"""12.200s / 12.233s 的 #8（+YLP320）：全幅 640x360 对照 + 放大对照 + 叠加。

坐标：pose_exp_results.json 的 bbox/kpts 为 0~1 归一化；视频 1920x1080 @30fps。
输出：
  _vis_12s_full640.png   两张 640x360 全画幅（骨架 + 目标框）
  _vis_12s_zoom.png      同一区域 4 倍放大（标注踝15/踝16、M、a、脚点）
  _vis_12s_overlay.png   同一底图叠两帧骨架 + 脚部 8 倍局部放大
"""
import json
import cv2
from PIL import Image, ImageDraw, ImageFont

VIDEO = 'annot.mp4'
SRC = 'pose_exp_results.json'
VAR = 'ylp640_320'
T0, T1 = 12.200, 12.233
FPS = 30.0
W, H = 1920, 1080
FW, FH = 640, 360            # 页面预览口径
ZOOM = 4
FONT = 'C:/Windows/Fonts/msyh.ttc'

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6),
         (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]

C_PREV = (60, 220, 140)      # 前一帧 绿
C_CURR = (255, 150, 40)      # 这一帧 橙
C_FOOT = (255, 45, 45)       # 脚点 红
C_A = (255, 225, 60)         # M / a 黄


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except OSError:
        return ImageFont.load_default()


def foot_of(p):
    """v3 口径：a=|踝15_y−踝16_y|/2，M=(躯干x, 框底y)，脚点=(M.x, M.y−a)，归一化。"""
    b = p['bbox']
    kp = p.get('kpts') or []
    tx = (b[0] + b[2]) / 2.0
    if kp:
        xs = [kp[i][0] for i in (5, 6, 11, 12) if i < len(kp) and kp[i][2] >= 0.2]
        if len(xs) >= 2:
            tx = sum(xs) / len(xs)
    a = 0.0
    if kp and len(kp) > 16 and kp[15][2] >= 0.2 and kp[16][2] >= 0.2:
        a = abs(kp[15][1] - kp[16][1]) / 2.0
    return tx, b[3] - a, a


def sample(rows, t):
    row = min(rows, key=lambda r: abs(r[0] - t))
    best = None
    for p in (row[1] or []):
        fx, fy, a = foot_of(p)
        d = abs(fx * W - 1380)
        if best is None or d < best[0]:
            best = (d, p, fx, fy, a)
    return row[0], best[1], best[2], best[3], best[4]


def grab(idx):
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit('读帧失败 idx=%d' % idx)
    return Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))


def draw_skel(dr, p, ox, oy, z, col, w=2, jr=3, lab_ank=False):
    kp = p.get('kpts') or []
    if len(kp) < 17:
        return
    pts = [((kp[i][0] * W - ox) * z, (kp[i][1] * H - oy) * z) for i in range(17)]
    for i, j in BONES:
        if kp[i][2] < 0.2 or kp[j][2] < 0.2:
            continue
        dr.line([pts[i][0], pts[i][1], pts[j][0], pts[j][1]], fill=col, width=w)
    for i in range(17):
        if kp[i][2] < 0.2:
            continue
        r = jr + (2 if i >= 15 else 0)
        dr.ellipse([pts[i][0] - r, pts[i][1] - r, pts[i][0] + r, pts[i][1] + r], fill=col)
    if lab_ank:
        f = font(15)
        for i, tag in ((15, '踝15'), (16, '踝16')):
            if kp[i][2] >= 0.2:
                dr.text((pts[i][0] + 10, pts[i][1] - 6), tag, font=f, fill=C_A)


def crop_of(p, pad=(70, 45)):
    b = p['bbox']
    return (max(0, int(b[0] * W) - pad[0]), max(0, int(b[1] * H) - pad[1]),
            min(W, int(b[2] * W) + pad[0]), min(H, int(b[3] * H) + pad[1]))


def headered(img, title, sub, bar=64):
    out = Image.new('RGB', (img.width, img.height + bar), (18, 18, 18))
    out.paste(img, (0, bar))
    d = ImageDraw.Draw(out)
    d.text((10, 6), title, font=font(21), fill=(255, 255, 255))
    d.text((10, 33), sub, font=font(16), fill=(175, 175, 175))
    return out


def main():
    rows = json.load(open(SRC, encoding='utf-8'))['people'][VAR]
    smp = []
    for t in (T0, T1):
        rt, p, fx, fy, a = sample(rows, t)
        smp.append((rt, p, fx, fy, a, grab(int(round(rt * FPS)))))

    # ---------- 1) 全画幅 640x360 ----------
    fulls = []
    for i, (rt, p, fx, fy, a, img) in enumerate(smp):
        f = img.resize((FW, FH), Image.LANCZOS)
        dr = ImageDraw.Draw(f)
        col = C_PREV if i == 0 else C_CURR
        draw_skel(dr, p, 0, 0, 1.0 / 3.0, col, w=1, jr=1)
        b = p['bbox']
        dr.rectangle([b[0] * FW, b[1] * FH, b[2] * FW, b[3] * FH], outline=(230, 230, 90), width=1)
        cx, cy = fx * FW, fy * FH
        dr.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], outline=C_FOOT, width=2)
        ttl = '12.200 s  第 366 帧（前一帧）' if i == 0 else '12.233 s  第 367 帧（这一帧）'
        fulls.append(headered(f, ttl, '640x360 页面口径｜#8 即黄框内的人｜红圈 = 脚点'))
    out = Image.new('RGB', (FW * 2 + 10, fulls[0].height), (0, 0, 0))
    out.paste(fulls[0], (0, 0))
    out.paste(fulls[1], (FW + 10, 0))
    out.save('_vis_12s_full640.png')
    print('full640', out.size)

    # ---------- 2) 4 倍放大对照 ----------
    panels = []
    for i, (rt, p, fx, fy, a, img) in enumerate(smp):
        x1, y1, x2, y2 = crop_of(p)
        c = img.crop((x1, y1, x2, y2)).resize(((x2 - x1) * ZOOM, (y2 - y1) * ZOOM), Image.LANCZOS)
        dr = ImageDraw.Draw(c)
        col = C_PREV if i == 0 else C_CURR
        draw_skel(dr, p, x1, y1, ZOOM, col, w=2, jr=3, lab_ank=True)
        b = p['bbox']
        dr.rectangle([(b[0] * W - x1) * ZOOM, (b[1] * H - y1) * ZOOM,
                      (b[2] * W - x1) * ZOOM, (b[3] * H - y1) * ZOOM], outline=(140, 140, 140), width=1)
        mx, my = (fx * W - x1) * ZOOM, (b[3] * H - y1) * ZOOM
        py = (fy * H - y1) * ZOOM
        dr.line([mx, my, mx, py], fill=C_A, width=2)
        dr.line([mx - 8, my, mx + 8, my], fill=C_A, width=2)
        dr.ellipse([mx - 8, py - 8, mx + 8, py + 8], outline=C_FOOT, width=3)
        dr.text((mx + 12, py - 8), '脚点', font=font(15), fill=C_FOOT)
        kp = p['kpts']
        sub = ('框宽 %.2f | 框底 y %.2f | 踝15 %.2f | 踝16 %.2f | a %.2f | 脚点 %.2f, %.2f  (px@640)'
               % ((b[2] - b[0]) * FW, b[3] * FH, kp[15][1] * FH, kp[16][1] * FH,
                  a * FH, fx * FW, fy * FH))
        ttl = '12.200 s（前一帧）' if i == 0 else '12.233 s（这一帧）'
        panels.append(headered(c, ttl, sub))
    hmax = max(pn.height for pn in panels)
    panels = [pn if pn.height == hmax else pn.resize((int(pn.width * hmax / pn.height), hmax), Image.LANCZOS)
              for pn in panels]
    out = Image.new('RGB', (sum(pn.width for pn in panels) + 10, hmax), (0, 0, 0))
    x = 0
    for pn in panels:
        out.paste(pn, (x, 0))
        x += pn.width + 10
    out.save('_vis_12s_zoom.png')
    print('zoom', out.size)

    # ---------- 3) 叠加 + 脚部 8 倍 ----------
    boxes = [crop_of(p) for _, p, *_ in smp]
    x1 = min(b[0] for b in boxes); y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes); y2 = max(b[3] for b in boxes)
    base = smp[0][5]
    crop = base.crop((x1, y1, x2, y2)).resize(((x2 - x1) * ZOOM, (y2 - y1) * ZOOM), Image.LANCZOS)
    dr = ImageDraw.Draw(crop)
    for i, (rt, p, fx, fy, a, _) in enumerate(smp):
        col = (70, 190, 255) if i == 0 else C_CURR
        draw_skel(dr, p, x1, y1, ZOOM, col, w=2, jr=2)
        mx, py = (fx * W - x1) * ZOOM, (fy * H - y1) * ZOOM
        r = 9 if i == 0 else 6
        dr.ellipse([mx - r, py - r, mx + r, py + r], outline=col, width=3)

    # 脚部局部：宽取与上图一致，中心落在两帧脚点中点
    fx0, fy0 = smp[0][2] * W, smp[0][3] * H
    fx1, fy1 = smp[1][2] * W, smp[1][3] * H
    cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2
    Z2 = 8
    hw = (crop.width / Z2) / 2.0
    hh = hw * 0.62
    ax1, ay1 = int(cx - hw), int(cy - hh * 0.55)
    ax2, ay2 = int(cx + hw), int(cy + hh * 0.45)
    ins = base.crop((ax1, ay1, ax2, ay2)).resize(((ax2 - ax1) * Z2, (ay2 - ay1) * Z2), Image.LANCZOS)
    di = ImageDraw.Draw(ins)
    for i, (rt, p, fx, fy, a, _) in enumerate(smp):
        col = (70, 190, 255) if i == 0 else C_CURR
        mx, py = (fx * W - ax1) * Z2, (fy * H - ay1) * Z2
        r = 16 if i == 0 else 11
        di.ellipse([mx - r, py - r, mx + r, py + r], outline=col, width=2)
        di.text((mx + r + 4, py - (22 if i == 0 else -6)), '12.200' if i == 0 else '12.233',
                font=font(15), fill=col)
    # 两脚点之间的连线 + 距离标注
    p0 = ((fx0 - ax1) * Z2, (fy0 - ay1) * Z2)
    p1 = ((fx1 - ax1) * Z2, (fy1 - ay1) * Z2)
    di.line([p0[0], p0[1], p1[0], p1[1]], fill=C_A, width=2)
    # 参照物：白框边长 = 页面 640 画布上的 1 个像素（= 原片 3 px = 此图 3*Z2 px）
    u = 3 * Z2
    bx, by = ins.width - u - 170, 30
    di.rectangle([bx, by, bx + u, by + u], outline=(255, 255, 255), width=2)
    cap = '白框边长 = 1 px（页面口径）'
    f14 = font(14)
    bb = di.textbbox((0, 0), cap, font=f14)
    di.rectangle([bx - 5, by + u + 4, bx + bb[2] + 5, by + u + bb[3] + 8], fill=(0, 0, 0))
    di.text((bx, by + u + 5), cap, font=f14, fill=(255, 255, 255))
    # 底部说明加深色底，避免压在白色球鞋上看不清
    for k, (txt, fs, col) in enumerate((('两圈相距 1.33 px = 原片 4 px = 上图 32 px', 16, C_A),
                                        ('（放大 8 倍看着远，其实只差 1 个多像素）', 15, (200, 200, 200)))):
        fk = font(fs)
        bb = di.textbbox((0, 0), txt, font=fk)
        y = ins.height - 52 + k * 24
        di.rectangle([6, y - 2, 6 + bb[2] + 8, y + bb[3] + 4], fill=(0, 0, 0))
        di.text((10, y), txt, font=fk, fill=col)
    di.text((8, 6), '脚部放大 8 倍：两帧脚点位置', font=font(17), fill=(240, 240, 240))

    top = headered(crop, '同一底图（12.200 s）叠加两帧骨架',
                   '蓝 = 12.200 s   橙 = 12.233 s   大圈 = 前一帧脚点   小圈 = 这一帧脚点')
    out = Image.new('RGB', (crop.width, top.height + ins.height + 6), (18, 18, 18))
    out.paste(top, (0, 0))
    out.paste(ins, (0, top.height + 6))
    out.save('_vis_12s_overlay.png')
    print('overlay', out.size)

    # ---------- 数字 ----------
    print('\n         t     框宽@640  框底y  踝15y  踝16y      a   脚点x   脚点y')
    for rt, p, fx, fy, a, _ in smp:
        b, kp = p['bbox'], p['kpts']
        print('  %8.3f %8.2f %7.2f %6.2f %6.2f %6.2f %7.2f %7.2f'
              % (rt, (b[2] - b[0]) * FW, b[3] * FH, kp[15][1] * FH, kp[16][1] * FH,
                 a * FH, fx * FW, fy * FH))
    d = smp[1][3] * FH - smp[0][3] * FH
    print('\n脚点 y 变化 %+.2f px @640（= %.1f px @1920）' % (d, d * 3))


if __name__ == '__main__':
    main()
