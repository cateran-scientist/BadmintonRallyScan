"""分析各类事件特征差异：重点是「击球」vs「球鞋声」到底差在哪。"""
import numpy as np

d = np.load('sig/newlib.npz', allow_pickle=True)
lab = d['label']
names = ['AUD', 'LIGHT', 'LAND', 'SHOE0', 'OTHER']
feats = [('dmax', '最大抬升dB'), ('dmean', '平均抬升dB'), ('centroid', '谱质心Hz'),
         ('flat', '谱平坦度'), ('hf', '高频占比'), ('lf', '低频占比'),
         ('rise_ms', '上升时间ms'), ('sharpness', '峰前后能量比'),
         ('dur_ms', '持续时间ms'), ('level_db', '绝对电平dB')]

print('%-8s %5s' % ('特征', '样本'), end='')
for n in names:
    print('%10s' % n, end='')
print()
for key, cn in feats:
    v = d[key]
    print('%-8s' % cn, end='')
    for n in names:
        m = lab == n
        if m.sum() == 0:
            print('%10s' % '-', end='')
        else:
            print('%10.2f' % np.median(v[m]), end='')
    print()

print()
print('（以上都是中位数）')
print()
print('=== SHOE0 锚点（用户确认的响亮球鞋声）逐个 ===')
for i in np.flatnonzero(lab == 'SHOE0'):
    print('  t=%.2f  dmax=%.1f 质心=%.0f 平坦度=%.3f 高频=%.2f 低频=%.2f 上升=%.1fms 峰前后比=%.2f 持续=%.1fms 电平=%.1f'
          % (d['t'][i], d['dmax'][i], d['centroid'][i], d['flat'][i], d['hf'][i],
             d['lf'][i], d['rise_ms'][i], d['sharpness'][i], d['dur_ms'][i], d['level_db'][i]))

print()
print('=== AUD（可闻击球）明细（前 20 个）===')
for i in np.flatnonzero(lab == 'AUD')[:20]:
    print('  t=%.2f  dmax=%.1f 质心=%.0f 平坦度=%.3f 高频=%.2f 上升=%.1fms 峰前后比=%.2f 持续=%.1fms'
          % (d['t'][i], d['dmax'][i], d['centroid'][i], d['flat'][i], d['hf'][i],
             d['rise_ms'][i], d['sharpness'][i], d['dur_ms'][i]))

print()
print('=== LIGHT（太轻听不见的击球）明细 ===')
for i in np.flatnonzero(lab == 'LIGHT'):
    print('  t=%.2f  dmax=%.1f 质心=%.0f 平坦度=%.3f 高频=%.2f 上升=%.1fms 峰前后比=%.2f 持续=%.1fms 电平=%.1f'
          % (d['t'][i], d['dmax'][i], d['centroid'][i], d['flat'][i], d['hf'][i],
             d['rise_ms'][i], d['sharpness'][i], d['dur_ms'][i], d['level_db'][i]))
