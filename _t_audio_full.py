# -*- coding: utf-8 -*-
"""离线跑 audio48 全片，对比流水线里的 _hits 数量，定位检测率去哪了。"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audio48

ROOT = os.path.dirname(os.path.abspath(__file__))
VID = os.path.join(ROOT, 'annot.mp4')
t0 = time.time()
x = audio48.read_audio(VID)
print('音频 %d 样本 (%.1fs)  用时 %.1fs' % (len(x), len(x)/48000.0, time.time()-t0), flush=True)
t_rel, E, FLAT, FLAT2 = audio48.band_env(x)
print('band_env 用时 %.1fs' % (time.time()-t0), flush=True)
ev = audio48.candidates(None, t_rel, E, FLAT, FLAT2)
print('原始候选 %d  用时 %.1fs' % (len(ev), time.time()-t0), flush=True)
for prof in ('detect', 'balanced', 'confidence'):
    sel = audio48.detect_hits(ev, prof)
    print('  profile=%-10s → %d 拍' % (prof, len(sel)), flush=True)
# 分档统计：是哪一条判据卡掉的
ok = [e for e in ev if e['rise'] >= audio48.HIT_RISE and e['lf6'] <= audio48.HIT_LF6
      and e['d_hf'] <= audio48.HIT_DHF and e['hf'] >= audio48.HIT_HFMIN]
print('\n基础四条件后剩 %d / %d' % (len(ok), len(ev)))
import collections
print('  rise<8 的: %d   lf6>22 的: %d   d_hf>240 的: %d   hf<-30 的: %d' % (
    sum(1 for e in ev if e['rise'] < audio48.HIT_RISE),
    sum(1 for e in ev if e['lf6'] > audio48.HIT_LF6),
    sum(1 for e in ev if e['d_hf'] > audio48.HIT_DHF),
    sum(1 for e in ev if e['hf'] < audio48.HIT_HFMIN)))
ok2 = audio48._nms(ok, audio48.HIT_GAP, '_s')
print('NMS 后 %d' % len(ok2))
# balanced 的三条通过率
ts = np.array([e['t'] for e in ok2])
c1=c2=c3=0
for i,e in enumerate(ok2):
    e['_s'] = e['rise'] - 0.4*max(0.0,e['lf6']-10) - 0.02*max(0.0,e['d_hf']-80)
for e in ok2:
    nn = int(((np.abs(ts-e['t'])<=2.0)).sum())-1
    e['n_near']=nn
    a = e['hf'] >= audio48.HIT2_HF and e['tail30'] <= audio48.HIT2_TAIL30 and nn >= audio48.HIT2_NEAR
    b = e['flat'] >= audio48.HIT2_FLAT and e['rise'] >= audio48.HIT2_RISE
    c = e['hf'] >= audio48.HIT2_HF + (audio48.HIT2_HF_LO-audio48.HIT2_HF) and e['tail30'] <= audio48.HIT2_TAIL_LO and nn >= audio48.HIT2_NEAR
    c1+=a; c2+=b; c3+=c
print('  条款A(hf高+tail短+不孤立) %d   条款B(平+起跳) %d   条款C(hf中+tail更短+不孤立) %d' % (c1,c2,c3))
print('  HIT2_HF=%.1f  HIT2_TAIL30=%.1f  HIT2_NEAR=%d  HIT2_FLAT=%.2f  HIT2_RISE=%.1f  HIT2_TAIL_LO=%.1f  HIT2_HF_LO=%.1f' % (
    audio48.HIT2_HF, audio48.HIT2_TAIL30, audio48.HIT2_NEAR, audio48.HIT2_FLAT,
    audio48.HIT2_RISE, audio48.HIT2_TAIL_LO, audio48.HIT2_HF_LO))
