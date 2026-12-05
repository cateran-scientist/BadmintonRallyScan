"""决定性检验：87 个「远处强干扰」到底是球鞋声，还是漏标的真击球？

方法：对每个事件做峰值对齐的时频图（去本底），分三类比较：
  HIT   = 41 个人标击球本体
  SHOE0 = 用户确认的 0.2~0.7s 响亮球鞋声
  FAR   = 87 个远处强干扰

看 FAR 的谱形落在 HIT 一侧还是 SHOE0 一侧。
"""
import json
import numpy as np
import cv2

SR = 48000
CLEAN_END = 175.0
NFFT, HOP = 1024, 256

st = json.load(open('app_state.json', encoding='utf-8'))
KEY = [k for k in st if k.lower().endswith('annot.mp4')][0]
d = st[KEY]
A = np.array(sorted(float(x) for x in d.get('hits_audible') or []))
A = A[A < CLEAN_END]

x = np.load('sig/clean48_175s.npy')
nf = 1 + (len(x) - NFFT) // HOP
ii = np.arange(NFFT)[None, :] + HOP * np.arange(nf)[:, None]
SP = np.abs(np.fft.rfft(x[ii] * np.hanning(NFFT), axis=1)).T
ft = (np.arange(nf) * HOP + NFFT / 2) / SR
f = np.fft.rfftfreq(NFFT, 1 / SR)

# 20 个 log 频带
NB = 20
ef = np.geomspace(150, 12000, NB + 1)
bands_idx = []
for i in range(NB):
    m = (f >= ef[i]) & (f < ef[i + 1])
    if m.any():
        bands_idx.append(np.flatnonzero(m))


def aligned_spectrum(t, half=0.20):
    """峰值对齐 + 减本底 的谱形（频带抬升 dB）"""
    i0 = max(0, int((t - half) / (HOP / SR)))
    i1 = min(nf, int((t + half) / (HOP / SR)))
    if i1 - i0 < 3:
        return None
    # 找能量峰（用宽带总能量）
    bandpow = np.array([SP[b, i0:i1].sum(0) for b in bands_idx])
    p = i0 + int(np.argmax(bandpow.sum(0)))
    a = max(0, p - int(0.030 / (HOP / SR)))
    b = min(nf, p + int(0.090 / (HOP / SR)))
    if b - a < 4:
        return None
    # 本底：事件前 0.35~0.10 秒
    b0 = max(0, p - int(0.35 / (HOP / SR)))
    b1 = max(a, p - int(0.06 / (HOP / SR)))
    if b1 - b0 < 2:
        return None
    out = []
    for bi in bands_idx:
        cur = SP[bi, a:b].mean(1)
        pre = SP[bi, b0:b1].mean(1)
        out.append(20 * np.log10((cur + 1e-9) / (pre + 1e-9)))
    return np.array(out)


z = np.load('sig/final_feat.npz', allow_pickle=True)
TP = z['t']; LEVEL = z['level']; distA = z['distA']
body = np.zeros(len(TP), bool)
for a in A:
    near = np.flatnonzero(np.abs(TP - a) <= 0.30)
    if len(near):
        body[near[np.argmax(LEVEL[near])]] = True
far = (~body) & (distA > 1.2) & (LEVEL >= 0.05)

hit_s, shoe_s, far_s = [], [], []
for i in np.flatnonzero(body):
    s = aligned_spectrum(float(TP[i]))
    if s is not None:
        hit_s.append(s)
for t in (0.22, 0.28, 0.34, 0.40, 0.46, 0.52, 0.58, 0.64):
    s = aligned_spectrum(t)
    if s is not None:
        shoe_s.append(s)
for i in np.flatnonzero(far):
    s = aligned_spectrum(float(TP[i]))
    if s is not None:
        far_s.append(s)

hit_s = np.array(hit_s); shoe_s = np.array(shoe_s); far_s = np.array(far_s)
print('HIT %d  SHOE0 %d  FAR %d' % (len(hit_s), len(shoe_s), len(far_s)))

print()
print('=== 20 段 log 频带抬升（dB，中位数）===')
print('频带中心Hz:', ' '.join('%5d' % int(np.sqrt(ef[i] * ef[i + 1])) for i in range(NB)))
print('  HIT   :', ' '.join('%5.1f' % v for v in np.median(hit_s, 0)))
print('  SHOE0 :', ' '.join('%5.1f' % v for v in np.median(shoe_s, 0)))
print('  FAR   :', ' '.join('%5.1f' % v for v in np.median(far_s, 0)))
print('  HIT-SH:', ' '.join('%5.1f' % v for v in (np.median(hit_s, 0) - np.median(shoe_s, 0))))
print('  FAR-SH:', ' '.join('%5.1f' % v for v in (np.median(far_s, 0) - np.median(shoe_s, 0))))
print('  FAR-HT:', ' '.join('%5.1f' % v for v in (np.median(far_s, 0) - np.median(hit_s, 0))))

# 相关性：每个 FAR 事件与 HIT 模板 / SHOE 模板 的相似度
ht = np.median(hit_s, 0); stp = np.median(shoe_s, 0)
hn = ht - ht.mean(); sn = stp - stp.mean()
hn /= np.linalg.norm(hn); sn /= np.linalg.norm(sn)
sim_h = far_s @ hn
sim_s = far_s @ sn
print()
print('=== FAR 事件跟两个模板的相关性 ===')
print('  与 HIT 模板相关: 中位 %.3f  p25 %.3f  p75 %.3f'
      % (np.median(sim_h), np.percentile(sim_h, 25), np.percentile(sim_h, 75)))
print('  与 SHOE模板相关: 中位 %.3f  p25 %.3f  p75 %.3f'
      % (np.median(sim_s), np.percentile(sim_s, 25), np.percentile(sim_s, 75)))
print('  跟 HIT 更像的: %d 个    跟 SHOE 更像的: %d 个'
      % (int((sim_h > sim_s).sum()), int((sim_s >= sim_h).sum())))

# 对照：HIT 事件自己的
hh = hit_s @ hn; hs = hit_s @ sn
print('  (对照) HIT 事件: 跟 HIT 模板 %.3f  跟 SHOE 模板 %.3f'
      % (np.median(hh), np.median(hs)))
ss = shoe_s @ hn; ss2 = shoe_s @ sn
print('  (对照) SHOE事件: 跟 HIT 模板 %.3f  跟 SHOE 模板 %.3f'
      % (np.median(ss), np.median(ss2)))

np.savez('sig/spec3.npz', hit=hit_s, shoe=shoe_s, far=far_s,
         far_t=TP[np.flatnonzero(far)][:len(far_s)], sim_h=sim_h, sim_s=sim_s)
print('已存 sig/spec3.npz')
