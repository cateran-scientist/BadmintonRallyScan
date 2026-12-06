import cv2, json, math, sys, io
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, '.')

cap = cv2.VideoCapture('annot.mp4')
FPS = cap.get(cv2.CAP_PROP_FPS)
VW = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
VH = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
FT = lambda s: ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', s)

d = json.load(open('pose_exp_results.json', encoding='utf-8'))
W, H = 640.0, 360.0
K, CONF = 0.46, 0.2

# (时间, 变体, 定位用的框(360p), 纵向留白比例, 标题, 备注)
PANELS = [
    (89.23, 'ylp640', (202, 150, 280, 292), 0.55,
     '真实的最极端姿势：跳起扣杀', '右小腿偏离竖直 55°，踝仍在膝下 12.3 px'),
    (157.47, 'ylp640_320', (453, 197, 498, 237), 0.85,
     '「小腿最水平」纪录保持者', '但这是 0.25 分的半截框，不是真踢腿'),
    (20.17, 'ylp640', (580, 177, 601, 239), 1.6,
     '唯一「判不了脚底」的时刻', '画面右边缘 0.32 分的半截框，踝/膝置信度 0.1'),
]


def grab(t):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * FPS)))
    ok, fr = cap.read()
    return Image.open(io.BytesIO(cv2.imencode('.png', fr)[1].tobytes())).convert('RGB')


def pick(var, t, box360):
    fi = int(round(t * 30))
    ps = d['people'][var][fi][1] or []
    for p in ps:
        b = p['bbox']
        if abs(b[0] * W - box360[0]) < 10 and abs(b[1] * H - box360[1]) < 10:
            return p
    return max(ps, key=lambda q: q['score'])


def panel(t, var, box360, padr, title, note):
    p = pick(var, t, box360)
    b, kp = p['bbox'], p['kpts']
    x1, y1, x2, y2 = b[0] * VW, b[1] * VH, b[2] * VW, b[3] * VH
    pad = padr * (y2 - y1)
    cx0 = max(0, int(x1 - pad))
    cy0 = max(0, int(y1 - pad * 0.75))
    cx1 = min(VW, int(x2 + pad))
    cy1 = min(VH, int(y2 + pad))
    im = grab(t).crop((cx0, cy0, cx1, cy1))
    sc = min(4.2, 620 / im.height)
    im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    dr = ImageDraw.Draw(im)
    P = lambda x, y: ((x - cx0) * sc, (y - cy0) * sc)

    dr.rectangle([P(x1, y1), P(x2, y2)], outline=(60, 220, 120), width=4)
    dr.text((P(x1, y1)[0] + 5, P(x1, y1)[1] + 3), 'score %.2f' % p['score'], font=FT(17), fill=(60, 220, 120))

    for i, lab in ((11, '髋'), (13, '膝'), (15, '踝'), (16, '踝')):
        c = P(kp[i][0] * VW, kp[i][1] * VH)
        if kp[i][2] < CONF:
            dr.ellipse([c[0] - 7, c[1] - 7, c[0] + 7, c[1] + 7], outline=(255, 80, 80), width=3)
            dr.text((c[0] + 9, c[1] - 9), '〇', font=FT(18), fill=(255, 80, 80))
            continue
        dr.ellipse([c[0] - 6, c[1] - 6, c[0] + 6, c[1] + 6], fill=(255, 235, 59), outline=(25, 25, 25), width=2)
        dr.text((c[0] + 9, c[1] - 9), lab, font=FT(17), fill=(255, 235, 59))

    # 脚底 = 踝沿小腿外延 0.46 倍
    soles = []
    for an, kn in ((15, 13), (16, 14)):
        if kp[an][2] < CONF or kp[kn][2] < CONF:
            continue
        sx = kp[an][0] + K * (kp[an][0] - kp[kn][0])
        sy = kp[an][1] + K * (kp[an][1] - kp[kn][1])
        soles.append((sx, sy, an))
        c = P(sx * VW, sy * VH)
        dr.line([P(kp[an][0] * VW, kp[an][1] * VH), c], fill=(0, 210, 255), width=3)
        dr.ellipse([c[0] - 8, c[1] - 8, c[0] + 8, c[1] + 8], fill=(0, 210, 255), outline=(0, 0, 0), width=2)

    # 膝水平线（取两只膝中较低的那条，即最宽松的参照）
    if kp[13][2] >= CONF and kp[14][2] >= CONF:
        ky = max(kp[13][1], kp[14][1]) * VH
        yy = P(0, ky)[1]
        for i in range(40):
            if i % 2:
                continue
            t0, t1 = i / 40, (i + 1) / 40
            dr.line([t0 * im.width, yy, t1 * im.width, yy], fill=(255, 110, 110), width=2)
        dr.text((6, yy - 22), '膝水平线', font=FT(16), fill=(255, 110, 110))

    # 脚点
    xs = [kp[i][0] for i in (5, 6, 11, 12) if kp[i][2] >= CONF]
    tx = sum(xs) / len(xs) if len(xs) >= 2 else (b[0] + b[2]) / 2
    if len(soles) == 2:
        my = (soles[0][1] + soles[1][1]) / 2
        yy = P(0, my)[1]
        for i in range(40):
            if i % 2:
                continue
            t0, t1 = i / 40, (i + 1) / 40
            dr.line([t0 * im.width, yy, t1 * im.width, yy], fill=(0, 210, 255), width=2)
        a = P(tx * VW, kp[11][1] * VH)
        for i in range(24):
            if i % 2:
                continue
            t0, t1 = i / 24, (i + 1) / 24
            y0 = a[1] + (yy - a[1]) * t0
            y1_ = a[1] + (yy - a[1]) * t1
            dr.line([a[0], y0, a[0], y1_], fill=(235, 235, 235), width=2)
        c = P(tx * VW, my * VH)
        dr.ellipse([c[0] - 11, c[1] - 11, c[0] + 11, c[1] + 11], outline=(80, 160, 255), width=4)

    stat = []
    for an, kn, sd in ((15, 13, '左'), (16, 14, '右')):
        if kp[an][2] < CONF or kp[kn][2] < CONF:
            stat.append('%s腿：踝/膝置信度 %.2f/%.2f → 这只脚底判不了'
                        % (sd, kp[an][2], kp[kn][2]))
            continue
        dy = (kp[an][1] - kp[kn][1]) * H
        dx = (kp[an][0] - kp[kn][0]) * W
        ln = math.hypot(dx, dy)
        stat.append('%s 踝−膝 Δy=%+.1f px｜小腿偏离竖直 %.0f°（垂直度 %.2f）'
                    % (sd, dy, math.degrees(math.acos(min(1, abs(dy) / ln))) if ln else 0,
                       dy / ln if ln else 0))
    return im, title, note, stat, t


panels = [panel(*P) for P in PANELS]
ROWH, TXT, gap = 470, 112, 16
cols = []
for im, title, note, stat, t in panels:
    r = ROWH / im.height
    cols.append((im.resize((int(im.width * r), ROWH), Image.LANCZOS), title, note, stat, t))

Wtot = max(max(c[0].width for c in cols) + 2 * gap + 24, 620)
Htot = 64 + sum(ROWH + TXT + 18 for c in cols)
cv_ = Image.new('RGB', (Wtot, Htot), (16, 16, 18))
dr = ImageDraw.Draw(cv_)
dr.text((16, 10), '脚底高于膝盖：170 s / 5100 帧 × 3 个变体里出现 0 次', font=FT(21), fill=(238, 238, 238))
dr.text((16, 38), '下面是 3 个代表性的帧（最接近的姿势、最极端的纪录、唯一判不了脚底的帧）', font=FT(15), fill=(168, 168, 168))
y = 64
for im, title, note, stat, t in cols:
    cv_.paste(im, ((Wtot - im.width) // 2, y))
    ty = y + ROWH + 5
    dr.text((gap + 6, ty), '%d:%05.2f  %s' % (int(t // 60), t % 60, title), font=FT(20), fill=(255, 215, 120))
    dr.text((gap + 6, ty + 26), note, font=FT(17), fill=(255, 140, 140))
    for i, s2 in enumerate(stat):
        dr.text((gap + 6, ty + 54 + i * 23), s2, font=FT(16), fill=(198, 198, 198))
    y += ROWH + TXT + 18
cv_.save('.screenshots/knee_check.png')
print('saved', cv_.size)
for im, title, note, stat, t in cols:
    print('%d:%05.2f %s | %s' % (int(t // 60), t % 60, title, note))
    for s2 in stat:
        print('   ', s2)
