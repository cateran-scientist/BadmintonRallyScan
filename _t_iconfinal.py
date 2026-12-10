# 最终预览：按 index.html 定稿的 drawEyeIcon / drawMuteIcon / drawDelIcon / drawAlignIcon
# 顺序 眼睛 → 喇叭 → 垃圾桶 → 对齐，1x（真实像素）与 5x 各一版
from PIL import Image, ImageDraw
import math

S, SS = 5, 4
BG = (12, 16, 21)

EYE_W, EYE_H = 15, 11
ALN_W, ALN_H = 14, 12
DEL_W, MUTE_W = 13, 18
TRKX = 32

W, H = 150, 96
img = Image.new('RGB', (W * SS, H * SS), BG)
d = ImageDraw.Draw(img)
def q(v): return v * SS
def line(x0, y0, x1, y1, col, w):
    d.line([q(x0), q(y0), q(x1), q(y1)], fill=col, width=max(1, round(w * SS)))

def eye(x, yTop, on):
    cy, cx = yTop + EYE_H/2, x + EYE_W/2
    col = (143,208,255) if on else (152,162,176)
    for sgn in (-1, 1):
        pts = [(q((1-t)**2*(x+.8) + 2*(1-t)*t*cx + t*t*(x+EYE_W-.8)),
                q((1-t)**2*cy + 2*(1-t)*t*(cy+sgn*8.5) + t*t*cy)) for t in [k/40 for k in range(41)]]
        d.line(pts, fill=col, width=int(1.3*SS), joint='curve')
    if on:
        d.ellipse([q(cx-2.5), q(cy-2.5), q(cx+2.5), q(cy+2.5)], fill=col)
    else:
        line(x+1.4, yTop+EYE_H-.8, x+EYE_W-1.4, yTop+.8, (194,106,106), 1.6)

def mute(x, cy, muted):
    col = (91,104,120) if muted else (159,208,255)
    mx = x + 7
    d.polygon([(q(mx-5),q(cy-2.5)),(q(mx-2),q(cy-2.5)),(q(mx+1.5),q(cy-6)),
               (q(mx+1.5),q(cy+6)),(q(mx-2),q(cy+2.5)),(q(mx-5),q(cy+2.5))], fill=col)
    if muted:
        line(mx+3, cy-4, mx+7, cy+4, (194,106,106), 1.2)
    else:
        d.line([(q(mx+1+4.5*math.cos(a)), q(cy+4.5*math.sin(a)))
                for a in [(-0.8+1.6*k/24) for k in range(25)]],
               fill=col, width=int(1.2*SS), joint='curve')

def trash(x, cy):
    col = (194,106,106)
    w = DEL_W
    line(x+4.6, cy-4.9, x+4.6, cy-6.1, col, 1.15)
    line(x+4.6, cy-6.1, x+w-4.6, cy-6.1, col, 1.15)
    line(x+w-4.6, cy-6.1, x+w-4.6, cy-4.9, col, 1.15)
    line(x+1.2, cy-4.2, x+w-1.2, cy-4.2, col, 1.3)
    line(x+2.4, cy-2.6, x+3.4, cy+5.6, col, 1.3)
    line(x+3.4, cy+5.6, x+w-3.4, cy+5.6, col, 1.3)
    line(x+w-3.4, cy+5.6, x+w-2.4, cy-2.6, col, 1.3)
    line(x+5.2, cy-1.1, x+5.4, cy+4.2, col, 1.0)
    line(x+w-5.2, cy-1.1, x+w-5.4, cy+4.2, col, 1.0)

def align(x, yTop):
    col = (127,211,168)
    cy = yTop + ALN_H/2
    hi, lo = (127, 211, 168), (74, 112, 94)
    th = 1.5
    def bar(x0, yy, x1, col):
        d.rectangle([q(x0), q(yy - th/2), q(x1), q(yy + th/2)], fill=col)
    bar(x+.8, yTop+1.35, x+13, lo)
    bar(x+.8, yTop+ALN_H-1.35, x+13, lo)
    bar(x+5.9, cy-2.15, x+13, hi)
    bar(x+5.9, cy+2.15, x+13, hi)
    d.polygon([(q(x+1.1), q(cy)), (q(x+4.7), q(cy-2.6)), (q(x+4.7), q(cy+2.6))], fill=hi)

def row(cy, has_ctrl=True, on=True, muted=False):
    eye(TRKX, cy - EYE_H/2, on)
    x = TRKX + EYE_W + 4
    mute(x, cy, muted); x += MUTE_W + 4
    if has_ctrl:
        trash(x, cy); x += DEL_W + 3
        align(x, cy - ALN_H/2)

row(18); row(52, False, False, True); row(86, True)

out = img.resize((W * SS // SS * S, H * S), Image.LANCZOS)
out.save('_t_icon_final5x.png')
img.resize((W, H), Image.LANCZOS).save('_t_icon_final1x.png')
print('ok', out.size)
