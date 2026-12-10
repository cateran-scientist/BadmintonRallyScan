"""检测级真值 + 追踪评估台（只读，不改生产）。

真值来源：labels/identity_labels_ylp640_256.json（人标：追踪号 → 段 → 谁）
          sig/pose_tracks_ylp640_256.json（那一版追踪的逐帧检测与号）
产物：每个检测框（帧, 框序号）→ who（人名下标，-1 = 未归人，None = 没标）

评估任何一版追踪（只要给出「每帧每个检测的号」）：
  · 串扰：一个号里出现 ≥2 个人
  · 断链：同一个人被切成几段，断点间隔多长
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
TRACKS = os.path.join(ROOT, 'sig', 'pose_tracks_ylp640_256.json')
LABELS = os.path.join(ROOT, 'labels', 'identity_labels_ylp640_256.json')
FPS = 30.0


def load():
    T = json.load(open(TRACKS, encoding='utf-8'))
    L = json.load(open(LABELS, encoding='utf-8'))
    data = L.get('data') or L
    names = data['names']
    assign = {int(k): v for k, v in data['assign'].items()}

    # 帧号 → [(id, who), ...]，顺序与 T['rows'][f]['dets'] 一致
    frames = []
    for r in T['rows']:
        f = int(round(r['t'] * FPS))
        row = []
        for d in r['dets']:
            who = None
            for s in assign.get(d['id'], ()):
                if s['f0'] <= f <= s['f1']:
                    who = s['who']
                    break
            row.append((d['id'], who))
        frames.append(row)
    return T, names, assign, frames


def box_of(T, f):
    return [d['bbox'] for d in T['rows'][f]['dets']]


def evaluate(T, names, frames, out_rows):
    """out_rows: 每帧一个 dict{'ids': [号,...], 'dets': [检测框下标或None,...]}

    返回统计字典。号可以是任意整数（不同版本编号不同）。
    """
    n_det = sum(len(r['dets']) for r in T['rows'])
    n_lab = sum(1 for f, row in enumerate(frames) for (_, w) in row if w is not None)
    known = sum(1 for f, row in enumerate(frames) for (_, w) in row if w is not None and w >= 0)

    # 每个新号：各人帧数
    per_id = {}
    for f, orow in enumerate(out_rows):
        for k, tid in enumerate(orow['ids']):
            if tid is None:
                continue
            gi = orow['dets'][k]
            w = frames[f][gi][1] if gi is not None else None
            rec = per_id.setdefault(tid, {'who': {}, 'frames': [], 'unlab': 0})
            rec['frames'].append(f)
            if w is None:
                rec['unlab'] += 1
            else:
                rec['who'][w] = rec['who'].get(w, 0) + 1

    # 串扰
    impure = []
    for tid, rec in per_id.items():
        ws = {w: n for w, n in rec['who'].items() if w >= 0 and n >= 2}
        if len(ws) >= 2:
            major = max(ws, key=ws.get)
            minor = {w: n for w, n in ws.items() if w != major}
            impure.append((tid, len(rec['frames']), names[major], ws[major],
                           {names[w]: n for w, n in minor.items()}, min(rec['frames']), max(rec['frames'])))

    # 断链：按人看时间线
    per_who = {}
    for f, orow in enumerate(out_rows):
        for k, tid in enumerate(orow['ids']):
            if tid is None:
                continue
            gi = orow['dets'][k]
            w = frames[f][gi][1] if gi is not None else None
            if w is None or w < 0:
                continue
            per_who.setdefault(w, []).append((f, tid))

    frag = {}
    for w, seq in per_who.items():
        seq.sort()
        ids = []
        breaks = []          # (前一段末帧, 后一段首帧, 间隔, 前号, 后号)
        prev_f, prev_id = None, None
        for f, tid in seq:
            if tid != prev_id:
                if prev_id is not None:
                    breaks.append({'f0': prev_f, 'f1': f, 'gap': f - prev_f, 'id0': prev_id, 'id1': tid})
                ids.append(tid)
            prev_f, prev_id = f, tid
        segs = []
        if seq:
            s0, sid = seq[0]
            last = s0
            for f, tid in seq[1:]:
                if tid != sid:
                    segs.append((s0, last, sid))
                    s0, sid = f, tid
                last = f
            segs.append((s0, last, sid))
        frag[w] = {'ids': ids, 'n_seg': len(segs), 'segs': segs, 'breaks': breaks,
                   'n_break': len(breaks),
                   'n_break_8': sum(1 for b in breaks if b['gap'] <= 8),
                   'n_break_30': sum(1 for b in breaks if 8 < b['gap'] <= 30),
                   'n_break_far': sum(1 for b in breaks if b['gap'] > 30)}

    return {
        'n_det': n_det, 'n_lab': n_lab, 'n_known': known,
        'n_ids': len(per_id),
        'impure': impure,
        'per_who': frag,
        'per_id': per_id,
    }


def report(st, names, title=''):
    print('=' * 74)
    print(title)
    print('真值覆盖 %d/%d（%.1f%%），其中 who>=0 %d' %
          (st['n_lab'], st['n_det'], st['n_lab'] / st['n_det'] * 100, st['n_known']))
    print('追踪号 %d 个' % st['n_ids'])
    im = st['impure']
    print('── 串扰：%d 个号里混了 ≥2 个人' % len(im))
    for tid, nf, maj, nmaj, minor, f0, f1 in sorted(im):
        print('   #%-3d 寿命 %4d 帧 %5.1f-%5.1fs  主 %s %d 帧  混入 %s'
              % (tid, nf, f0 / FPS, f1 / FPS, maj, nmaj,
                 '、'.join('%s %d' % (a, b) for a, b in minor.items())))
    print('── 断链（只看已标的人）')
    tot_seg = tot_b8 = tot_b30 = tot_far = 0
    for w in sorted(st['per_who']):
        fr = st['per_who'][w]
        tot_seg += fr['n_seg']
        tot_b8 += fr['n_break_8']
        tot_b30 += fr['n_break_30']
        tot_far += fr['n_break_far']
        print('   %-4s 号数 %2d  段数 %2d  断点 %2d（≤8帧 %d / 9~30 帧 %d / >30 帧 %d）'
              % (names[w], len(fr['ids']), fr['n_seg'], fr['n_break'],
                 fr['n_break_8'], fr['n_break_30'], fr['n_break_far']))
    print('   合计 段数 %d，断点 %d（≤8帧 %d / 9~30 帧 %d / >30 帧 %d）'
          % (tot_seg, tot_b8 + tot_b30 + tot_far, tot_b8, tot_b30, tot_far))
    return st


if __name__ == '__main__':
    T, names, assign, frames = load()
    # 用「现在这一版」的号回放一遍：每帧 ids = 检测自带的号
    out = []
    for f, r in enumerate(T['rows']):
        out.append({'ids': [d['id'] for d in r['dets']], 'dets': list(range(len(r['dets'])))})
    st = evaluate(T, names, frames, out)
    report(st, names, '基线：现行这一版追踪（人标就是照它标的）')
