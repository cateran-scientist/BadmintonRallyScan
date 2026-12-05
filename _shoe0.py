"""精细分析 0~1s：找出那个「非常响亮的球鞋声」到底在什么位置、什么频段。"""
import numpy as np

SR = 48000
x = np.load('sig/clean48_175s.npy')


def stft(x, nfft=1024, hop=256):
    w = np.hanning(nfft)
    n = 1 + (len(x) - nfft) // hop
    idx = np.arange(nfft)[None, :] + hop * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * w, axis=1)).T
    f = np.fft.rfftfreq(nfft, 1 / SR)
    return f, S


def db(S):
    return 20 * np.log10(S + 1e-9)


print('=== 0~1.0s 每 50ms 的能量包络 ===')
for i in range(20):
    a = int(i * 0.05 * SR)
    b = int((i + 1) * 0.05 * SR)
    seg = x[a:b]
    rms = float(np.sqrt((seg ** 2).mean()))
    pk = float(np.abs(seg).max())
    bar = '#' * int(40 * rms / 0.05)
    print('%5.2f-%.2fs  RMS=%.5f  峰值=%.5f  %s' % (i * .05, (i + 1) * .05, rms, pk, bar))

print()
print('=== 0~1.0s 频谱（每 100ms 一列，dB）===')
f, S = stft(x[:int(1.0 * SR)])
D = db(S)
bands = [(0, 300), (300, 900), (900, 1900), (1900, 3200), (3200, 4700), (4700, 6800), (6800, 12000)]
print('时间窗     ', '  '.join('%6d-%-5d' % (a, b) for a, b in bands))
for i in range(10):
    a = int(i * 0.1 * SR)
    b = int((i + 1) * 0.1 * SR)
    f2, S2 = stft(x[a:b], 1024, 512)
    D2 = db(S2)
    row = []
    for lo, hi in bands:
        m = (f2 >= lo) & (f2 < hi)
        row.append('%8.1f' % D2[m].mean())
    print('%.1f-%.1fs ' % (i * .1, (i + 1) * .1), '  '.join(row))
