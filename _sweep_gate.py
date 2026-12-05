# -*- coding: utf-8 -*-
"""离线扫门控参数：用 sig/run_v9.npz 里落盘的运动数组 + 音频候选重建 DetectJob，
复用生产的 _hits/_core/_segment，扫 STRENGTH / NEAR_PEAK / ALL_PEAK / NEAR_MIN。"""
import sys
import threading
import types

import numpy as np

import rally_stream
import eval_hits

stub = types.ModuleType('app_server')
stub.STATE_LOCK = threading.RLock()
stub.get_state = lambda p: {'auto': [], 'auto_hits': [], 'detectedUntil': 0}
stub.save_state = lambda: None
sys.modules['app_server'] = stub

D = np.load('sig/run_v9.npz', allow_pickle=True)
mt, mn, ma = D['mt'], D['mn'], D['ma']
rises = D['rises']
H, R, _, _ = eval_hits.load()
print('运动帧 %d，音频帧 %d，人标 %d 拍 / %d 回合' % (len(mt), len(rises), len(H), len(R)))

# 重建 job（不跑视频）
job = rally_stream.DetectJob(r'P:\tracknet\annot.mp4', 0.0, 600.63)
job.stopped = True          # 防止意外启动线程
with job._m_lock:
    job._mt, job._mn, job._ma = mt, mn, ma
with job._a_lock:
    job.rises_by_pass = {0: [tuple(r) for r in rises], 1: []}
job.vpass = 0
job.pass_start = 0.0

hits_all = job._hits(600.63)
print('音频候选 %d 个（%.0f/min）' % (len(hits_all), len(hits_all) / 10.01))

# 每个候选的运动峰值，供诊断
cand = []
for t, s in hits_all:
    npk, apk = job._mpeak(t)
    cand.append((t, s, npk, apk))
cand_np = np.array(cand)


def run_one(st, npp, app, nmin):
    rally_stream.STRENGTH = st
    rally_stream.NEAR_PEAK = npp
    rally_stream.ALL_PEAK = app
    rally_stream.NEAR_MIN = nmin
    segs = job._segment(hits_all, 600.63, final=True)
    A = np.array([t for t, _ in job._valid])
    G = [(g['start'], g['end']) for g in segs]
    rec35 = float(np.mean([np.min(np.abs(A - h)) <= 0.35 for h in H])) if len(A) else 0.0
    rec50 = float(np.mean([np.min(np.abs(A - h)) <= 0.50 for h in H])) if len(A) else 0.0
    _, prec, nin, _ = eval_hits.pr(H, A, R, 0.35)
    h, m, ms, f = eval_hits.eval_rally(R, G)
    f1 = 2 * h / max(1, 2 * h + m + ms + f)
    return dict(st=st, npp=npp, app=app, nmin=nmin, n=len(A), rec35=rec35, rec50=rec50,
                prec=prec, nin=nin, h=h, m=m, ms=ms, f=f, f1=f1, nseg=len(G), A=A, G=G)


rows = []
for st in (1.0, 1.1, 1.3, 1.5, 1.8):
    for npp in (0.030, 0.040, 0.050):
        for app in (0.060, 0.080, 0.100):
            for nmin in (0.018, 0.010, 0.004):
                rows.append(run_one(st, npp, app, nmin))

print('\n== 按 F1 排序 top12 ==')
print('%5s %6s %6s %6s | %5s %6s %6s | %12s | %4s' %
      ('STR', 'NEAR', 'ALL', 'NMIN', '拍数', '检测率.35', '精确.35', '回 h/m/ms/f', 'F1'))
for r in sorted(rows, key=lambda x: -x['f1'])[:12]:
    print('%5.2f %6.3f %6.3f %6.3f | %5d %6.1f%% %6.1f%% | %2d/%d/%d/%d  | %.2f'
          % (r['st'], r['npp'], r['app'], r['nmin'], r['n'], 100 * r['rec35'], 100 * r['prec'],
             r['h'], r['m'], r['ms'], r['f'], r['f1']))
print('\n== 按检测率排序 top8（F1>=0.80 才列）==')
for r in sorted([x for x in rows if x['f1'] >= 0.80], key=lambda x: -x['rec35'])[:8]:
    print('%5.2f %6.3f %6.3f %6.3f | %5d %6.1f%% %6.1f%% | %2d/%d/%d/%d  | %.2f'
          % (r['st'], r['npp'], r['app'], r['nmin'], r['n'], 100 * r['rec35'], 100 * r['prec'],
             r['h'], r['m'], r['ms'], r['f'], r['f1']))

# ---- 诊断最优 F1 配置下 29 个漏检的归因 ----
best = max(rows, key=lambda x: x['f1'])
A = best['A']
print('\n== 最优配置 STRENGTH=%.2f NEAR=%.3f ALL=%.3f NMIN=%.3f：漏检归因 =='
      % (best['st'], best['npp'], best['app'], best['nmin']))
attr = dict(no_cand=0, weak=0, motion=0, other=0)
miss_list = []
for h in H:
    if np.min(np.abs(A - h)) <= 0.35:
        continue
    # 声音窗内最强候选
    w = (cand_np[:, 0] >= h - 0.65) & (cand_np[:, 0] <= h + 0.15)
    if not w.any():
        attr['no_cand'] += 1
        miss_list.append((h, '无候选', 0, 0, 0))
        continue
    i = np.flatnonzero(w)[np.argmax(cand_np[w, 1])]
    t, s, npk, apk = cand_np[i]
    if s < best['st']:
        attr['weak'] += 1
        tag = '强度'
    elif npk < best['npp'] and not (apk >= best['app'] and npk >= best['nmin']):
        attr['motion'] += 1
        tag = '运动'
    else:
        attr['other'] += 1
        tag = '其他(断链/双击)'
    miss_list.append((h, tag, s, npk, apk))
for h, tag, s, npk, apk in miss_list:
    print('  mark %7.2f  %-8s strength %.2f  near %.3f  all %.3f' % (h, tag, s, npk, apk))
print('归因合计：', attr)
