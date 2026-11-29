import sys
from PIL import Image

src = r"P:\tracknet\sig\app_v5.png"
im = Image.open(src)
print(im.size, im.mode)
W, H = im.size
# 左上角视频区域
box = (0, 0, int(W * 0.30), int(H * 0.20))
im.crop(box).resize((int((box[2]-box[0])*1.6), int((box[3]-box[1])*1.6)), Image.LANCZOS).save(r"P:\tracknet\sig\crop_tl.png")
# 顶部整条
im.crop((0, 0, W, int(H*0.08))).save(r"P:\tracknet\sig\crop_top.png")
print("ok")
