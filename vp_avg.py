# -*- coding: utf-8 -*-
"""阶段 N：平均抬升谱对比（信息量最大的一张图）+ 导出可听样本清单。

平均能把随机差异抹掉，把「击球 vs 干扰」的系统性差异凸显出来。
"""
import json
import os
import wave
import numpy as np
import cv2
import vp_evt as E
import vp_imp as IM
import vp_contrast as CT

SR = 48000

rows = json.load(open('sig/short_rows.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')
L, hop = IM.logmel(x, sr)
hop_ms = IM.HOP / SR * 1000.0
NB = L.shape[0]

hits = [r for r in rows if r['label'] == 'hit']
lands = [r for r in rows if r['label'] == 'land']
others = [r for r in rows if r['label'] == 'other']


def avg_rise(times, pre=0.05, post=0.20, back=0.32):
    """对一组事件求「相对本底的抬升」平均谱（NB, nfr）。"""
    ms_per = hop_ms
    i0r = int(pre * 1000 / ms_per)
    i1r = int(post * 1000 / ms_per)
    br = int(back * 1000 / ms_per)
    acc = None
    n = 0
    for t in times:
        i0 = int((t - pre) * 1000 / ms_per)
        i1 = i0 + i1r
        b0 = int((t - back) * 1000 / ms_per)
        b1 = int((t - pre) * 1000 / ms_per)
        if i0 < 0 or i1 > L.shape[1] or b1 - b0 < 5:
            continue
        seg = L[:, i0:i1].astype(np.float64)
        base = np.median(L[:, b0:b1], axis=1, keepdims=True)
        D = seg - base
        # 沿时间归一化（除以峰值），让强弱不影响形状
        D = D - D.max()
        acc = D if acc is None else acc + D
        n += 1
    return acc / max(n, 1), n


AH, nh = avg_rise([r['t'] for r in hits])
AL, nl = avg_rise([r['t'] for r in lands])
AO, no = avg_rise([r['t'] for r in others[:400]])
print('平均谱样本数: hit %d, land %d, other %d' % (nh, nl, no))

# 画三行对比（同一色标）
def draw(D, title, path, width=520, height=240):
    Dc = np.clip(D, -22, 6)
    img = ((Dc - Dc.min()) / (Dc.max() - Dc.min() + 1e-9) * 255).astype(np.uint8)
    img = cv2.applyColorMap(255 - img, cv2.COLORMAP_INFERNO)
    img = cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR)
    for hz in (500, 1000, 2000, 4000, 6000, 8000):
        mel = 2595 * np.log10(1 + hz / 700.0)
        mel_hi = 2595 * np.log10(1 + 8000 / 700.0)
        y = int(height * (1 - mel / mel_hi))
        cv2.line(img, (0, y), (width, y), (70, 70, 70), 1)
        cv2.putText(img, '%dk' % (hz // 1000), (3, max(9, y - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (210, 210, 210), 1)
    cv2.rectangle(img, (0, 0), (width, 18), (0, 0, 0), -1)
    cv2.putText(img, title, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imwrite(path, img)
    return img


imgs = [draw(AH, 'HIT avg (n=%d)' % nh, 'sig/_a.png'),
        draw(AL, 'LAND avg (n=%d)' % nl, 'sig/_b.png'),
        draw(AO, 'OTHER avg (n=%d)' % no, 'sig/_c.png')]
canvas = np.vstack(imgs)
cv2.imwrite('sig/avg_cmp.png', canvas)
print('已保存 sig/avg_cmp.png')

# ---------- 导出可听样本（带清单） ----------
os.makedirs('sig/aud', exist_ok=True)


def export(name, times, pre=0.20, post=0.40):
    out = []
    for k, t in enumerate(times):
        i0 = max(0, int((t - pre) * SR))
        i1 = min(len(x), int((t + post) * SR))
        seg = (x[i0:i1] * 32767).astype(np.int16)
        p = 'sig/aud/%s_%02d_t%06.2f.wav' % (name, k, t)
        w = wave.open(p, 'wb')
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(seg.tobytes())
        w.close()
        out.append((p, round(t, 2)))
    return out


# 球鞋声候选：高频占比高 + 离击球/落地远 + 事件明显
shoe = sorted([r for r in others if r['hf_frac'] > 0.03 and r['dh'] > 0.8 and r['dl'] > 0.8],
              key=lambda r: -r['hf_frac'])
manifest = {
    'HIT': export('HIT', [r['t'] for r in hits[:8]]),
    'LAND': export('LAND', [r['t'] for r in lands[:8]]),
    'SHOE_CAND': export('SHOE', [r['t'] for r in shoe[:8]]),
}
json.dump(manifest, open('sig/aud_manifest.json', 'w'), ensure_ascii=False, indent=1)
print('球鞋候选 %d 个，已导出 8 个' % len(shoe))
for k, v in manifest.items():
    print(' ', k, [t for _, t in v])
