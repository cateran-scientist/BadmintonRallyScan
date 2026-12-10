# -*- coding: utf-8 -*-
"""给「送进第二步精修的原始图」——不放大，1:1 显示。

第二步（YLP320/YLP256）的输入不是整帧，而是：
  以第一步框为中心、边长 = max(框宽,框高)*1.25 的正方形，从 1920x1080 原片裁出来，
  再 letterbox 到 320x320（或 256x256）。

本脚本输出：
  _vis_12s_crop_raw.png   裁剪区原像素（1920 尺度，1:1，不缩放）+ 框/骨架/脚点
  _vis_12s_net320.png     网络真正吃进去的 320x320 letterbox 图（1:1）
  _vis_12s_crop_stack.png 两帧叠在同一张裁剪底图上

坐标：pose_exp_results.json 的 bbox/kpts 是 0~1 归一化（相对 1920x1080）。
"""
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIDEO = 'annot.mp4'
SRC = 'pose_exp_results.json'
VAR = 'ylp640_320'
T0, T1 = 12.200, 12.233
FPS = 30.0
W, H = 1920, 1080
FW, FH = 640, 360
CROP_EXPAND = 1.25          # pose_exp.py 同值
NET = 320                   # ylp640_320 的输入边长
FONT = 'C:/Windows/Fonts/msyh.ttc'

BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6),
         (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
         (11, 13), (13, 15), (12, 14), (14, 16)]

C_PREV = (60, 220, 140)
C_CURR = (255, 150, 40)
C_FOOT = (255, 45, 45)
C_A = (255, 225, 60)
C_BOX = (235, 235, 90)


def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except OSError:
        return ImageFont.load_default()


def foot_of(p):
    """v3：a=|踝15_y-踝16_y|/2, M=(躯干x, 框底y), 脚点=(M.x, M.y-a)。返回 1920 像素坐标。"""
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
    return tx * W, (b[3] - a) * H, a * H, tx


def sample(rows, t):
    row = min(rows, key=lambda r: abs(r[0] - t))
    best = None
    for p in (row[1] or []):
        fx, fy, a, ntx = foot_of(p)
        d = abs(fx - 1380)
        if best is None or d < best[0]:
            best = (d, p, fx, fy, a, ntx)
    return row[0], best[1], best[2], best[3], best[4], best[5]


def grab(idx):
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    if not ok:
        raise SystemExit('读帧失败 idx=%d' % idx)
    return fr  # BGR


def crop_of(bbox_norm):
    """按 pose_exp.py:235 的口径算裁剪区（这里用存盘 bbox，即第二步精修后的框）。

    pose_exp.py 里 side 是在 640 坐标下算的：max(宽,高)*1.25，再 *3 换到 1920。
    等价于在 1920 尺度上 max(宽,高)*1.25 —— 注意宽除以 1920、高除以 1080，
    换回像素必须各用各的分母，否则高度会被放大 1920/1080 = 1.78 倍。
    """
    bw = (bbox_norm[2] - bbox_norm[0]) * W
    bh = (bbox_norm[3] - bbox_norm[1]) * H
    cx = (bbox_norm[0] + bbox_norm[2]) / 2 * W
    cy = (bbox_norm[1] + bbox_norm[3]) / 2 * H
    side = max(bw, bh) * CROP_EXPAND
    x0 = int(max(0, cx - side / 2)); y0 = int(max(0, cy - side / 2))
    x1 = int(min(W, cx + side / 2)); y1 = int(min(H, cy + side / 2))
    return x0, y0, x1, y1


def draw_skel(dr, p, ox, oy, col, w=2, r=2):
    kp = p.get('kpts') or []
    if len(kp) < 17:
        return
    pts = [(kp[i][0] * W - ox, kp[i][1] * H - oy) for i in range(17)]
    for i, j in BONES:
        if kp[i][2] < 0.2 or kp[j][2] < 0.2:
            continue
        dr.line([pts[i][0], pts[i][1], pts[j][0], pts[j][1]], fill=col, width=w)
    for i in range(17):
        if kp[i][2] < 0.2:
            continue
        rr = r + 1 if i >= 15 else r
        dr.ellipse([pts[i][0] - rr, pts[i][1] - rr, pts[i][0] + rr, pts[i][1] + rr], fill=col)


def headered(img, title, sub, bar=56):
    """标题栏自适应宽度：文字放不下就加宽画布（图像本身不动、不缩放）。"""
    f18, f14 = font(18), font(14)
    need = max(ImageDraw.Draw(img).textlength(title, font=f18),
               ImageDraw.Draw(img).textlength(sub, font=f14)) + 20
    w = int(max(img.width, need))
    out = Image.new('RGB', (w, img.height + bar), (18, 18, 18))
    out.paste(img, (0, bar))
    d = ImageDraw.Draw(out)
    d.text((10, 4), title, font=f18, fill=(255, 255, 255))
    d.text((10, 29), sub, font=f14, fill=(175, 175, 175))
    return out


def ruler(dr, x, y, unit=3, label='3px', fs=12):
    """画一个边长 unit px 的白框：= 640 画布上的 unit/3 像素。"""
    dr.rectangle([x, y, x + unit, y + unit], outline=(255, 255, 255), width=1)
    txt = label
    bb = dr.textbbox((0, 0), txt, font=font(fs))
    dr.rectangle([x - 2, y + unit + 2, x + max(unit, bb[2]) + 4, y + unit + bb[3] + 6], fill=(0, 0, 0))
    dr.text((x, y + unit + 3), txt, font=font(fs), fill=(255, 255, 255))


def main():
    rows = json.load(open(SRC, encoding='utf-8'))['people'][VAR]
    smp = []
    for t in (T0, T1):
        rt, p, fx, fy, a, ntx = sample(rows, t)
        fr = grab(int(round(rt * FPS)))
        smp.append(dict(rt=rt, p=p, fx=fx, fy=fy, a=a, ntx=ntx, fr=fr,
                        crop=crop_of(p['bbox'])))

    for s in smp:
        b = s['p']['bbox']
        print('t=%.3f 框@1920 [%d,%d,%d,%d]  crop=%s  边长=%d'
              % (s['rt'], b[0] * W, b[1] * H, b[2] * W, b[3] * H, s['crop'],
                 s['crop'][2] - s['crop'][0]))
    print('脚点 @1920: (%.2f, %.2f) -> (%.2f, %.2f)   dy=%.2f px@1920 = %.2f px@640'
          % (smp[0]['fx'], smp[0]['fy'], smp[1]['fx'], smp[1]['fy'],
             smp[1]['fy'] - smp[0]['fy'], (smp[1]['fy'] - smp[0]['fy']) / 3))

    # ---------- 1) 原像素裁剪，1:1 ----------
    panels = []
    for i, s in enumerate(smp):
        x0, y0, x1, y1 = s['crop']
        im = Image.fromarray(cv2.cvtColor(s['fr'][y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        dr = ImageDraw.Draw(im)
        col = C_PREV if i == 0 else C_CURR
        draw_skel(dr, s['p'], x0, y0, col, w=1, r=2)
        b = s['p']['bbox']
        dr.rectangle([b[0] * W - x0, b[1] * H - y0, b[2] * W - x0, b[3] * H - y0],
                     outline=C_BOX, width=1)
        fx, fy = s['fx'] - x0, s['fy'] - y0
        mx, my = s['ntx'] * W - x0, b[3] * H - y0
        # M 与 a
        dr.line([mx, my, fx, fy], fill=C_A, width=1)
        dr.ellipse([mx - 2, my - 2, mx + 2, my + 2], fill=C_A)
        dr.line([fx - 5, fy, fx + 5, fy], fill=C_FOOT, width=1)
        dr.line([fx, fy - 5, fx, fy + 5], fill=C_FOOT, width=1)
        dr.ellipse([fx - 4, fy - 4, fx + 4, fy + 4], outline=C_FOOT, width=1)
        kp = s['p']['kpts']
        for k, tag in ((15, '15'), (16, '16')):
            if kp[k][2] >= 0.2:
                px, py = kp[k][0] * W - x0, kp[k][1] * H - y0
                dr.text((px + 5, py - 12), tag, font=font(11), fill=C_A)
        ruler(dr, im.width - 40, 8, 3, '3px')
        sub = ('裁剪区原像素 %dx%d｜框 [%d,%d]-[%d,%d]｜a=%.1fpx 脚点=(%.1f, %.1f)'
               % (im.width, im.height, b[0] * W, b[1] * H, b[2] * W, b[3] * H,
                  s['a'], s['fx'], s['fy']))
        ttl = '12.200 s（第 366 帧）' if i == 0 else '12.233 s（第 367 帧）'
        panels.append(headered(im, ttl, sub))

    gap = 12
    out = Image.new('RGB', (sum(p.width for p in panels) + gap, max(p.height for p in panels)), (0, 0, 0))
    x = 0
    for pn in panels:
        out.paste(pn, (x, 0)); x += pn.width + gap
    out.save('_vis_12s_crop_raw.png')
    print('crop_raw', out.size)

    # ---------- 2) 网络 320x320 输入（letterbox） ----------
    net_panels = []
    for i, s in enumerate(smp):
        x0, y0, x1, y1 = s['crop']
        crop = s['fr'][y0:y1, x0:x1]
        h, w = crop.shape[:2]
        r = min(NET / w, NET / h)
        nw, nh = int(round(w * r)), int(round(h * r))
        canvas = np.full((NET, NET, 3), 114, np.uint8)
        dx, dy = (NET - nw) // 2, (NET - nh) // 2
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

        def T(px, py):          # 1920 -> 320 letterbox
            return ((px - x0) * r + dx, (py - y0) * r + dy)

        dr = ImageDraw.Draw(im)
        col = C_PREV if i == 0 else C_CURR
        kp = s['p']['kpts']
        pts = [T(kp[k][0] * W, kp[k][1] * H) for k in range(17)]
        for a_, b_ in BONES:
            if kp[a_][2] < 0.2 or kp[b_][2] < 0.2:
                continue
            dr.line([pts[a_][0], pts[a_][1], pts[b_][0], pts[b_][1]], fill=col, width=1)
        for k in range(17):
            if kp[k][2] < 0.2:
                continue
            dr.ellipse([pts[k][0] - 1.5, pts[k][1] - 1.5, pts[k][0] + 1.5, pts[k][1] + 1.5], fill=col)
        b = s['p']['bbox']
        p1, p2 = T(b[0] * W, b[1] * H), T(b[2] * W, b[3] * H)
        dr.rectangle([p1[0], p1[1], p2[0], p2[1]], outline=C_BOX, width=1)
        fx, fy = T(s['fx'], s['fy'])
        dr.ellipse([fx - 3, fy - 3, fx + 3, fy + 3], outline=C_FOOT, width=1)
        act = '放大' if r > 1 else '缩小'
        net_panels.append(headered(im, '12.200 s' if i == 0 else '12.233 s',
                                   '网络输入 %dx%d（1:1）｜裁片 %d → 320 %s %.2fx｜灰边 %d px'
                                   % (NET, NET, x1 - x0, act, r, dy)))

    out = Image.new('RGB', (sum(p.width for p in net_panels) + gap, net_panels[0].height), (0, 0, 0))
    x = 0
    for pn in net_panels:
        out.paste(pn, (x, 0)); x += pn.width + gap
    out.save('_vis_12s_net320.png')
    print('net320', out.size)

    # ---------- 3) 两帧叠在同一裁剪底图 ----------
    boxes = [s['crop'] for s in smp]
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes); y1 = max(b[3] for b in boxes)
    base = smp[0]['fr'][y0:y1, x0:x1]
    bimg = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB))
    bw = bimg.width
    im = Image.new('RGB', (bw + 136, bimg.height), (18, 18, 18))   # 右侧留白给文字
    im.paste(bimg, (0, 0))
    dr = ImageDraw.Draw(im)
    for i, s in enumerate(smp):
        col = (70, 190, 255) if i == 0 else C_CURR
        draw_skel(dr, s['p'], x0, y0, col, w=1, r=2)
        fx, fy = s['fx'] - x0, s['fy'] - y0
        # 十字而非圆圈：圆圈半径大于两点间距时会盖住"其实只差一点"这件事
        dr.line([fx - 6, fy, fx + 6, fy], fill=col, width=1)
        dr.line([fx, fy - 6, fx, fy + 6], fill=col, width=1)
    p0 = (smp[0]['fx'] - x0, smp[0]['fy'] - y0)
    p1 = (smp[1]['fx'] - x0, smp[1]['fy'] - y0)
    dr.line([p0[0], p0[1], p1[0], p1[1]], fill=C_A, width=1)
    # 把 4 px 的差用引线画到右侧留白处说明，避免文字压在脚上
    lbx = bw + 8
    lby = min(int((p0[1] + p1[1]) / 2) - 26, im.height - 4 * 14 - 10)
    dr.line([p0[0] + 2, p0[1], lbx - 3, lby + 22], fill=C_A, width=1)
    for k, (txt, col) in enumerate((('● 12.200', (70, 190, 255)),
                                    ('● 12.233', C_CURR),
                                    ('↑ 相差 4 px（原片）', C_A),
                                    ('= 1.33 px（640 画布）', C_A))):
        fs = font(11)
        bb = dr.textbbox((0, 0), txt, font=fs)
        dr.rectangle([lbx - 3, lby + k * 14 - 1, lbx + bb[2] + 4, lby + k * 14 + bb[3] + 2], fill=(0, 0, 0))
        dr.text((lbx, lby + k * 14), txt, font=fs, fill=col)
    ruler(dr, im.width - 40, 8, 3, '3px')
    out = headered(im, '同一底图（12.200 s 原像素，1:1）叠加两帧',
                   '蓝 = 12.200 s   橙 = 12.233 s   十字 = 脚点')
    out.save('_vis_12s_crop_stack.png')
    print('crop_stack', out.size)


if __name__ == '__main__':
    main()
