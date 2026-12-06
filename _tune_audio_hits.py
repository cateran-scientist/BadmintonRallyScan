# -*- coding: utf-8 -*-
"""离线调试「机标击球（声音）」：固定标尺 ±0.20 s、只算「有声击球」。

不改 audio48.py / rally_stream.py / app_server.py，只在本脚本里试参数。

用法：
  python _tune_audio_hits.py diag   # 基线 + 漏检附近候选详情
  python _tune_audio_hits.py eval   # 各改进方案的检测率 / 可信度对比

口径：
  真值 = app_state.json 的 man_events 里 type=='hit_audible' 且 t<=T_MAX（不含发球）
  检测率 = 真值里有多少在 ±0.20 s 内有机标点
  可信度 = 机标点里有多少在 ±0.20 s 内有真值
"""
import json
import sys

import numpy as np

import audio48
import rally_stream as RS
import _demucs_ab as AB

SR = audio48.SR
HOP = audio48.HOP
NFFT = audio48.NFFT
T_MAX = 170.0
TOL = 0.20
CACHE = r'P:\tracknet\sig\clean48_175s.npy'


def fmt(t):
    m = int(t // 60)
    s = t - 60 * m
    return '%d:%05.2f' % (m, s)


def load_truth(t_max=T_MAX):
    d = json.load(open(r'P:\tracknet\app_state.json', encoding='utf-8'))
    v = d[[x for x in d if x.lower().endswith('annot.mp4')][0]]
    ts = [e['t'] for e in v['man_events']
          if e['type'] == 'hit_audible' and e['t'] <= t_max]
    return np.array(sorted(ts), float)


def metrics(mk, truth, tol=TOL):
    mk = np.array(sorted(float(t) for t in mk if float(t) <= T_MAX), float)
    if not len(mk):
        return 0.0, 0.0, truth, mk
    det = np.array([np.min(np.abs(mk - t)) <= tol for t in truth])
    good = np.array([np.min(np.abs(truth - t)) <= tol for t in mk])
    return det.mean(), good.mean(), truth[~det], mk[~good]


def report(name, mk, truth, tol=TOL, verbose=True):
    mkf = np.array([float(t) for t in mk if float(t) <= T_MAX], float)
    rec, prec, miss, fp = metrics(mk, truth, tol)
    nd = int(round(rec * len(truth)))
    ng = int(round(prec * len(mkf))) if len(mkf) else 0
    print('[%s] 机标 %d / 真值 %d  ±%.2fs  检测率 %.1f%% (%d/%d)  可信度 %.1f%% (%d/%d)'
          % (name, len(mkf), len(truth), tol, 100 * rec, nd,
             len(truth), 100 * prec, ng, len(mkf)))
    if verbose and len(miss):
        print('   漏检:', ' '.join(fmt(t) for t in miss))
    if verbose and len(fp):
        print('   误报:', ' '.join(fmt(t) for t in fp))
    return rec, prec, miss, fp


# ---------------------------------------------------------------- 候选与峰值
def build_candidates(x):
    ev = AB.candidates_all(x)          # 与线上同口径：4 s 一片 + 1 s 上下文
    times = np.array([e['t'] for e in ev], float)
    hfs = np.array([e['hf'] for e in ev], float)
    floor = RS.DetectJob._hf_floor(times, hfs)
    return ev, times, hfs, floor


def peak_env(x):
    """全片 1.5–20 kHz 能量包络，用于把起跳时间对齐到冲击峰。"""
    t, E, FLAT, FLAT2 = audio48.band_env(x)
    E2 = 10 * np.log10(sum(10 ** (E[:, k] / 10) for k in (2, 3, 4, 5)))
    return t, E2


def frame_of(t):
    return int(round((t * SR - NFFT / 2.0) / HOP))


def peak_time(t, t_env, E2, span=0.45):
    i = frame_of(t)
    i0 = max(0, i)
    i1 = min(len(E2), i + int(span * SR / HOP) + 1)
    if i1 <= i0:
        return float(t)
    return float(t_env[i0 + int(np.argmax(E2[i0:i1]))])


def drop_info(h, ev, times):
    """复现 drop_shoe_hits 的判定，返回 (是否保留, 原因)。"""
    if RS._definite_shoe(h):
        return False, 'definite_shoe(f2on=%.3f,harm=%.1f)' % (
            h.get('flat2_on', 1.0), h.get('harm', 0.0))
    if RS._landing_sound(h):
        return False, 'landing(lf6=%.1f,d_low=%.0f)' % (
            h.get('lf6', -99), h.get('d_low', 999))
    if RS._speech_like(h):
        return False, 'speech(hf=%.1f)' % h.get('hf', -99)
    if RS._narrow_impact(h):
        lo = int(np.searchsorted(times, h['t'] - RS.SHOE_GUARD[1]))
        hi = int(np.searchsorted(times, h['t'] + RS.SHOE_GUARD[1], side='right'))
        wit = any(abs(q['t'] - h['t']) >= RS.SHOE_GUARD[0] and not RS._narrow_impact(q)
                  for q in ev[lo:hi])
        if not wit:
            return False, 'narrow_no_witness'
    if RS._harmonic_impact(h):
        lo = int(np.searchsorted(times, h['t'] - RS.HARM_WIT))
        hi = int(np.searchsorted(times, h['t'] + RS.HARM_WIT, side='right'))
        wit = any(abs(q['t'] - h['t']) >= RS.SHOE_GUARD[0]
                  and q.get('rise', 0.0) >= RS.HARM_WIT_RISE
                  and q.get('harm', 0.0) < RS.HARM_WIT_HARM
                  and not RS._narrow_impact(q)
                  for q in ev[lo:hi])
        if wit:
            return False, 'harmonic_witnessed'
    return True, ''


def describe(e):
    return ('t=%s rise=%5.1f hf=%6.1f lf6=%6.1f flat=%.3f f2on=%.3f f2pk=%.3f '
            'd_hf=%4.0f tail30=%6.2f harm=%5.1f cover=%2.0f'
            % (fmt(e['t']), e['rise'], e['hf'], e['lf6'], e['flat'],
               e.get('flat2_on', 1.0), e.get('flat2_pk', 1.0), e['d_hf'],
               e['tail30'], e.get('harm', -1), e.get('cover2', -1)))


def diag():
    x = audio48.read_wav48(CACHE)
    truth = load_truth()
    print('音频 %.2fs  真值 %d 拍（有声击球，<=%s）' % (len(x) / SR, len(truth), fmt(T_MAX)))
    ev, times, hfs, floor = build_candidates(x)
    print('候选 %d' % len(ev))
    hs = audio48.detect_hits(ev, 'balanced', hf_floor=floor)
    kept = RS.drop_shoe_hits(hs, ev, times)
    base = [h['t'] for h in kept]
    rec, prec, miss, fp = report('基线', base, truth)
    print()

    t_env, E2 = peak_env(x)
    pmk = [peak_time(t, t_env, E2) for t in base]
    report('基线+峰值对齐(全部)', pmk, truth)
    print()

    print('=== 漏检附近 ±1.2 s 的候选 ===')
    for m in miss:
        print('--- 漏检 %s' % fmt(m))
        lo = int(np.searchsorted(times, m - 1.2))
        hi = int(np.searchsorted(times, m + 1.2, side='right'))
        for e in ev[lo:hi]:
            ok, why = drop_info(e, ev, times)
            pk = peak_time(e['t'], t_env, E2)
            inbal = any(abs(e['t'] - h['t']) < 1e-9 for h in hs)
            print('  %s pk=%s bal=%d keep=%d %s' % (
                describe(e), fmt(pk), inbal, ok, why))
    print()

    print('=== 机标点明细（基线） ===')
    for h in kept:
        pk = peak_time(h['t'], t_env, E2)
        print('  %s pk=%s  %s' % (fmt(h['t']), fmt(pk), describe(h)))


KNOWN_SHOES = [4.45, 5.13, 68.11, 69.33, 8.33, 53.10, 92.70, 101.06]


def audit():
    x = audio48.read_wav48(CACHE)
    truth = load_truth()
    ev, times, hfs, floor = build_candidates(x)
    t_env, E2 = peak_env(x)

    print('=== 已知球鞋摩擦声附近候选 ===')
    for s in KNOWN_SHOES:
        lo = int(np.searchsorted(times, s - 0.25))
        hi = int(np.searchsorted(times, s + 0.25, side='right'))
        if lo >= hi:
            print('  %s 附近没有候选' % fmt(s))
            continue
        e = max(ev[lo:hi], key=lambda z: z['rise'])
        print('  %s  %s' % (fmt(s), describe(e)))

    print()
    print('=== 被 _definite_shoe 无条件删掉、但形态像强冲击的候选（rise>=15, hf>=-5, d_hf<=250）===')
    for e in ev:
        if not (e['t'] <= T_MAX and RS._definite_shoe(e)):
            continue
        if e['rise'] < 15.0 or e['hf'] < -5.0 or e['d_hf'] > 250:
            continue
        d = float(np.min(np.abs(truth - e['t']))) if len(truth) else 99
        pk = peak_time(e['t'], t_env, E2)
        dpk = float(np.min(np.abs(truth - pk))) if len(truth) else 99
        print('  %s pk=%s dtru=%+.2f dpk=%+.2f | %s' % (
            fmt(e['t']), fmt(pk), d, dpk, describe(e)))

    print()
    print('=== 漏检点附近的细包络峰（6–20k / 1.5–20k）===')
    t_full, Ef, FLAT, FLAT2 = audio48.band_env(x)
    HF = 10 * np.log10(10 ** (Ef[:, 4] / 10) + 10 ** (Ef[:, 5] / 10))
    for m in [t for t in truth if np.min(np.abs(np.array([h['t'] for h in
              audio48.detect_hits(ev, 'balanced', hf_floor=floor)] + [0]) - t)) > TOL]:
        i = frame_of(m)
        i0, i1 = max(0, i - int(0.5 * SR / HOP)), min(len(HF), i + int(0.5 * SR / HOP))
        seg2 = E2[i0:i1]
        segH = HF[i0:i1]
        print('  漏检 %s: 1.5-20k 峰 %s (%.1f dB), 6-20k 峰 %s (%.1f dB)' % (
            fmt(m), fmt(t_full[i0 + int(np.argmax(seg2))]), seg2.max(),
            fmt(t_full[i0 + int(np.argmax(segH))]), segH.max()))


def fine():
    """打印指定时刻附近各频带包络（10 ms 一列），看冲击峰到底在哪。"""
    ts = [float(a) for a in sys.argv[2:]] or [8.97, 90.85, 103.77, 165.60]
    x = audio48.read_wav48(CACHE)
    t, E, FLAT, FLAT2 = audio48.band_env(x)
    HF = 10 * np.log10(10 ** (E[:, 4] / 10) + 10 ** (E[:, 5] / 10))
    E2 = 10 * np.log10(sum(10 ** (E[:, k] / 10) for k in (2, 3, 4, 5)))
    for c in ts:
        print('=== %s ===' % fmt(c))
        i0 = max(0, frame_of(c - 0.40))
        i1 = min(len(t), frame_of(c + 0.40))
        step = max(1, int(round(0.010 * SR / HOP)))
        print('      t      b0     b1     b2     b3     b4     b5     HF     E2')
        for i in range(i0, i1, step):
            print('  %s %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f'
                  % (fmt(t[i]), E[i, 0], E[i, 1], E[i, 2], E[i, 3],
                     E[i, 4], E[i, 5], HF[i], E2[i]))


def detect_hits_shoeaware(ev, block, profile='balanced', hf_floor=None):
    """detect_hits 的两层 NMS 版本：
    - 鞋声候选不参与 NMS 竞争（不抢占真正击球的位置）；
    - n_near（2 s 内是否还有别的击球）仍按「全部候选的 NMS 结果」算，
      与线上现有行为一致，避免把靠鞋声作邻的点误判为孤立点。
    """
    hf_lo_delta = audio48.HIT2_HF_LO - audio48.HIT2_HF
    ok = [e for e in ev
          if e['rise'] >= audio48.HIT_RISE and e['lf6'] <= audio48.HIT_LF6
          and e['d_hf'] <= audio48.HIT_DHF and e['hf'] >= audio48.HIT_HFMIN]
    for e in ok:
        e['_s'] = (e['rise'] - 0.4 * max(0.0, e['lf6'] - 10)
                   - 0.02 * max(0.0, e['d_hf'] - 80))
    sel_all = audio48._nms(ok, audio48.HIT_GAP, '_s')
    sel = audio48._nms([e for e in ok if not block(e)], audio48.HIT_GAP, '_s')
    ts_all = np.array([e['t'] for e in sel_all], float)
    out = []
    for e in sel:
        e['n_near'] = int((np.abs(ts_all - e['t']) <= 2.0).sum()) - 1
        hf_hi = audio48.HIT2_HF if hf_floor is None else float(hf_floor(e))
        hf_lo = hf_hi + hf_lo_delta
        good = ((e['hf'] >= hf_hi and e['tail30'] <= audio48.HIT2_TAIL30
                 and e['n_near'] >= audio48.HIT2_NEAR)
                or (e['flat'] >= audio48.HIT2_FLAT and e['rise'] >= audio48.HIT2_RISE)
                or (e['hf'] >= hf_lo and e['tail30'] <= audio48.HIT2_TAIL_LO
                    and e['n_near'] >= audio48.HIT2_NEAR))
        if good:
            out.append(e)
    return out


def drop_shoe_hits_v2(hits, ev, times):
    """drop_shoe_hits 的放松版：只放宽「说话声」这一条。

    线上 _speech_like 会把「各频带都不高 + 低频没有起跳」的轻击球当成说话声删掉；
    2:46.42 就是这种情况（rise=21、hf=4、30 ms 掉 8 dB），用户确认它是真实击球。
    这里只在这种点仍具备冲击形态（rise>=18、hf>=-2、tail30<=-5）时保留。
    """
    out = []
    for h in hits:
        if RS._definite_shoe(h) or RS._landing_sound(h):
            continue
        if RS._speech_like(h):
            soft = (h.get('rise', 0.0) >= 18.0 and h.get('hf', -99.0) >= -2.0
                    and h.get('tail30', 0.0) <= -5.0)
            if not soft:
                continue
        if RS._narrow_impact(h):
            lo = int(np.searchsorted(times, h['t'] - RS.SHOE_GUARD[1]))
            hi = int(np.searchsorted(times, h['t'] + RS.SHOE_GUARD[1], side='right'))
            wit = any(abs(q['t'] - h['t']) >= RS.SHOE_GUARD[0] and not RS._narrow_impact(q)
                      for q in ev[lo:hi])
            if not wit:
                continue
        if RS._harmonic_impact(h):
            lo = int(np.searchsorted(times, h['t'] - RS.HARM_WIT))
            hi = int(np.searchsorted(times, h['t'] + RS.HARM_WIT, side='right'))
            wit = any(abs(q['t'] - h['t']) >= RS.SHOE_GUARD[0]
                      and q.get('rise', 0.0) >= RS.HARM_WIT_RISE
                      and q.get('harm', 0.0) < RS.HARM_WIT_HARM
                      and not RS._narrow_impact(q)
                      for q in ev[lo:hi])
            if wit:
                continue
        out.append(h)
    return out


def eval_variants():
    x = audio48.read_wav48(CACHE)
    truth = load_truth()
    ev, times, hfs, floor = build_candidates(x)
    print('候选 %d  真值 %d（±%.2fs，只算有声击球，机标点也只统计 <=%s）'
          % (len(ev), len(truth), TOL, fmt(T_MAX)))
    print()

    def run(name, ev_use, gap=None):
        old = audio48.HIT_GAP
        if gap is not None:
            audio48.HIT_GAP = gap
        try:
            hs = audio48.detect_hits(ev_use, 'balanced', hf_floor=floor)
            kept = RS.drop_shoe_hits(hs, ev, times)
        finally:
            audio48.HIT_GAP = old
        return [h['t'] for h in kept]

    base = run('base', ev)
    report('基线', base, truth)
    tr2 = truth[np.abs(truth - 8.97) > 0.05]
    report('基线（去掉疑似误标 0:08.97）', base, tr2)
    print()

    ev_noshoe = [e for e in ev if not RS._definite_shoe(e)]
    v = run('noshoe', ev_noshoe)
    report('A 鞋声候选不参与 NMS', v, truth)
    report('A（去掉 0:08.97）', v, tr2)
    print()

    ev_hard = [e for e in ev if not (RS._definite_shoe(e) or RS._landing_sound(e)
                                     or RS._speech_like(e))]
    v = run('hard', ev_hard)
    report('B 鞋声/球落/说话候选都不参与 NMS', v, truth)
    report('B（去掉 0:08.97）', v, tr2)
    print()

    v = run('noshoe_gap20', ev_noshoe, gap=0.20)
    report('C A + NMS 间隔 0.20s', v, truth)
    report('C（去掉 0:08.97）', v, tr2)
    print()

    v = run('noshoe_gap15', ev_noshoe, gap=0.15)
    report('D A + NMS 间隔 0.15s', v, truth)
    report('D（去掉 0:08.97）', v, tr2)
    print()

    hs2 = detect_hits_shoeaware(ev, RS._definite_shoe)
    g = [h['t'] for h in RS.drop_shoe_hits(hs2, ev, times)]
    report('G 两层 NMS（鞋声不抢位，n_near 仍按全量）', g, truth)
    report('G（去掉 0:08.97）', g, tr2)
    print()

    hs3 = detect_hits_shoeaware(
        ev, lambda e: RS._definite_shoe(e) or RS._landing_sound(e) or RS._speech_like(e))
    h = [h['t'] for h in RS.drop_shoe_hits(hs3, ev, times)]
    report('H G 的封禁范围扩到鞋声/球落/说话', h, truth)
    report('H（去掉 0:08.97）', h, tr2)
    print()

    i_hits = drop_shoe_hits_v2(detect_hits_shoeaware(ev, RS._definite_shoe), ev, times)
    i = [z['t'] for z in i_hits]
    report('I G + 放宽「说话声」一条（救轻击球）', i, truth)
    tr3 = np.sort(np.r_[truth, 166.42])
    report('I + 把用户确认的 2:46.42 也当真值', i, tr3)
    report('G + 把 2:46.42 也当真值', g, tr3)
    print()

    t_env, E2 = peak_env(x)
    report('E 基线 + 全部对齐冲击峰', [peak_time(t, t_env, E2) for t in base], truth)
    vp = [peak_time(t, t_env, E2) for t in v]
    report('F D + 全部对齐冲击峰', vp, truth)
    print()

    print('=== 变体相对基线的新增/丢失 ===')
    b = set(round(t, 3) for t in base)
    cand = [('A', run('a', ev_noshoe)),
            ('B', run('b', ev_hard)),
            ('C', run('c', ev_noshoe, gap=0.20)),
            ('D', run('d', ev_noshoe, gap=0.15)),
            ('G', [h['t'] for h in RS.drop_shoe_hits(
                detect_hits_shoeaware(ev, RS._definite_shoe), ev, times)]),
            ('H', [h['t'] for h in RS.drop_shoe_hits(
                detect_hits_shoeaware(
                    ev, lambda e: RS._definite_shoe(e) or RS._landing_sound(e)
                    or RS._speech_like(e)), ev, times)])]
    for nm, mk in cand:
        s = set(round(t, 3) for t in mk)
        add, lose = sorted(s - b), sorted(b - s)
        print('%s 机标 %d  新增: %s  丢失: %s' % (
            nm, len(mk), ' '.join(fmt(t) for t in add) or '-',
            ' '.join(fmt(t) for t in lose) or '-'))


def eval_shoe_thr():
    """扫「窄带 + 低谐波」这条鞋声硬阈值（现为 5.5），看能否只清掉弱误报。"""
    x = audio48.read_wav48(CACHE)
    truth = np.sort(np.r_[load_truth(), 166.42])
    ev, times, hfs, floor = build_candidates(x)
    orig = RS._definite_shoe
    for thr in (5.5, 5.2, 5.0, 4.8, 4.5):
        def shoe(e, thr=thr):
            f = e.get('flat2_on', 1.0)
            h = e.get('harm', 0.0)
            return ((f < RS.SHOE_F2_ON_DEF and h >= RS.SHOE_HARM_DEF)
                    or (f < 0.05 and h >= thr))
        RS._definite_shoe = shoe
        hs = audio48.detect_hits(ev, 'balanced', hf_floor=floor, block=RS._nms_block)
        mk = [h['t'] for h in RS.drop_shoe_hits(hs, ev, times)]
        report('鞋声第二阈值 %.1f' % thr, mk, truth)
    RS._definite_shoe = orig


def prod_eval():
    """直接跑改动后的生产代码，确认离线指标与调参结果一致。"""
    x = audio48.read_wav48(CACHE)
    truth = load_truth()
    ev, times, hfs, floor = build_candidates(x)
    hs = audio48.detect_hits(ev, 'balanced', hf_floor=floor, block=RS._nms_block)
    mk = [h['t'] for h in RS.drop_shoe_hits(hs, ev, times)]
    tr = np.sort(np.r_[truth, 166.42])
    report('生产代码（真值含用户确认的 2:46.42）', mk, tr)
    report('生产代码（严格：2:46.42 不算真值）', mk, truth)
    report('生产代码（再去掉疑似误标 0:08.97）', mk, tr[np.abs(tr - 8.97) > 0.05])


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'diag'
    if cmd == 'diag':
        diag()
    elif cmd == 'audit':
        audit()
    elif cmd == 'fine':
        fine()
    elif cmd == 'eval':
        eval_variants()
    elif cmd == 'prod':
        prod_eval()
    elif cmd == 'shoethr':
        eval_shoe_thr()
    else:
        print('未知命令:', cmd)


if __name__ == '__main__':
    main()
