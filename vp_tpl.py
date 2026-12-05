# -*- coding: utf-8 -*-
"""阶段 E：模板法 + 导出可听样本。

1) 用 73 个确认击球建「击球模板」，13 个落地建「落地模板」
2) 对全部候选做归一化互相关
3) 导出 WAV 片段：击球 / 落地 / 我认定的球鞋声 / 疑似球鞋声，供人工核对
"""
import json
import wave
import numpy as np
import vp_evt as E

SR = 48000
PRE, POST = 0.030, 0.120          # 事件窗：前 30ms + 后 120ms
L = int(PRE * SR)
N = int((PRE + POST) * SR)

rows = json.load(open('sig/ev_lib2.json', encoding='utf-8'))
x, sr = E.read_wav('sig/clean48_175s.wav')
assert sr == SR

T = np.array([r['t'] for r in rows])
hit_rows = [r for r in rows if r['label'] == 'hit']
land_rows = [r for r in rows if r['label'] == 'land']
other_rows = [r for r in rows if r['label'] == 'other']


def grab(t):
    i0 = int(round((t - PRE) * SR))
    i1 = i0 + N
    if i0 < 0 or i1 > len(x):
        return None
    return x[i0:i1].astype(np.float32)


def norm(w):
    w = w - w.mean()
    n = np.linalg.norm(w)
    return w / n if n > 1e-9 else w


def template(rs):
    ws = []
    for r in rs:
        w = grab(r['t'])
        if w is None:
            continue
        # 对齐到窗内能量峰
        e = np.abs(w)
        pk = int(np.argmax(e))
        w = np.roll(w, -pk)
        ws.append(w / max(np.max(np.abs(w)), 1e-9))
    return np.mean(ws, axis=0)


TH = template(hit_rows)
TL = template(land_rows)
print('击球模板 %s，落地模板 %s' % (TH.shape, TL.shape))

# 候选之间的模板相关
cand = [r for r in rows]
C = np.zeros(len(cand))
D = np.zeros(len(cand))
for i, r in enumerate(cand):
    w = grab(r['t'])
    if w is None:
        continue
    e = np.abs(w)
    pk = int(np.argmax(e))
    w = np.roll(w, -pk)
    nw = norm(w)
    C[i] = float(nw @ norm(TH))
    D[i] = float(nw @ norm(TL))

for i, r in enumerate(cand):
    r['cor_hit'] = float(C[i])
    r['cor_land'] = float(D[i])

HI = [i for i, r in enumerate(cand) if r['label'] == 'hit']
LI = [i for i, r in enumerate(cand) if r['label'] == 'land']
OI = [i for i, r in enumerate(cand) if r['label'] == 'other']
ch = np.array([C[i] for i in HI])
cl = np.array([C[i] for i in LI])
co = np.array([C[i] for i in OI])
print('\n=== 与击球模板的归一化相关 ===')
print('真击球  : 中位 %.3f  p10 %.3f  p90 %.3f' % (np.median(ch), np.percentile(ch, 10), np.percentile(ch, 90)))
print('落地声  : 中位 %.3f  p90 %.3f' % (np.median(cl), np.percentile(cl, 90)))
print('其他    : 中位 %.3f  p90 %.3f  p99 %.3f  max %.3f'
      % (np.median(co), np.percentile(co, 90), np.percentile(co, 99), co.max()))
for thr in (0.55, 0.6, 0.65, 0.7, 0.75):
    hit_pass = int((ch > thr).sum())
    oth_pass = int((co > thr).sum())
    print('  阈值 %.2f: 击球 %d/%d 保留, 其他 %d 个也通过' % (thr, hit_pass, len(HI), oth_pass))

# ---------- 导出 WAV 供人工核对 ----------
def export(name, times):
    import os
    os.makedirs('sig/clips', exist_ok=True)
    paths = []
    for k, t in enumerate(times):
        i0 = int(round((t - 0.25) * SR))
        i1 = int(round((t + 0.35) * SR))
        i0 = max(0, i0)
        i1 = min(len(x), i1)
        seg = (x[i0:i1] * 32767).astype(np.int16)
        p = 'sig/clips/%s_%02d_t%06.2f.wav' % (name, k, t)
        w = wave.open(p, 'wb')
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(seg.tobytes())
        w.close()
        paths.append(p)
    return paths


# 我的「球鞋声」定义：高频占比高、不是模板命中、且不在任何击球/落地附近
hit_times = T[HI]
land_times = T[LI]
shoe_idx = []
for i in OI:
    if C[i] >= 0.45 or cand[i]['high'] <= 0.75:
        continue
    if len(hit_times) and np.min(np.abs(hit_times - cand[i]['t'])) <= 1.0:
        continue
    if len(land_times) and np.min(np.abs(land_times - cand[i]['t'])) <= 1.0:
        continue
    shoe_idx.append(i)
shoe_idx.sort(key=lambda i: -cand[i]['high'])
print('\n我认定的「高频非模板」事件（疑似球鞋声）候选 %d 个' % len(shoe_idx))

json.dump([dict(t=cand[i]['t'], cor_hit=float(C[i]), cor_land=float(D[i]),
                high=cand[i]['high'], centroid=cand[i]['centroid'], flat=cand[i]['flat'],
                attack_ms=cand[i]['attack_ms'], dur_ms=cand[i]['dur_ms'],
                env_snr=cand[i]['env_snr'], label='other') for i in OI],
          open('sig/other_feats.json', 'w'), ensure_ascii=False)

p1 = export('HIT', [cand[i]['t'] for i in HI[:8]])
p2 = export('LAND', [cand[i]['t'] for i in LI[:8]])
p3 = export('SHOE', [cand[i]['t'] for i in shoe_idx[:8]])
print('导出：HIT %d, LAND %d, SHOE %d' % (len(p1), len(p2), len(p3)))
json.dump(dict(hit=p1, land=p2, shoe=p3), open('sig/clips.json', 'w'), ensure_ascii=False, indent=1)
