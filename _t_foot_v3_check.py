"""v3 脚点口径（§27）落地验证：JS 与 Python 逐框比对 + 抖动实测。

用法：venv/Scripts/python.exe _t_foot_v3_check.py
只读 pose_exp_results.json，不碰任何生产文件。
"""
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app_server as A

W, H = 1920.0, 1080.0
SRC = 'pose_exp_results.json'


def py_foot(bbox_n, kp_n):
    """归一化进 → 归一化出，走生产代码 A._foot_point。"""
    b = [bbox_n[0] * W, bbox_n[1] * H, bbox_n[2] * W, bbox_n[3] * H]
    kp = None
    if kp_n:
        kp = [[q[0] * W, q[1] * H, q[2]] for q in kp_n]
    x, y = A._foot_point(b, kp)
    return x / W, y / H


def old_foot(bbox_n, kp_n):
    """v2 口径（§17.7）复刻，用于新旧对比。"""
    b = bbox_n
    tx = (b[0] + b[2]) / 2.0
    if kp_n:
        xs = [kp_n[i][0] for i in (5, 6, 11, 12) if i < len(kp_n) and kp_n[i][2] >= 0.2]
        if len(xs) >= 2:
            tx = sum(xs) / len(xs)
    ys = []
    if kp_n:
        for ai, ki in ((15, 14), (16, 13)):
            if ai >= len(kp_n) or ki >= len(kp_n):
                continue
            a, k = kp_n[ai], kp_n[ki]
            if a[2] < 0.2 or k[2] < 0.2:
                continue
            if not (a[1] > k[1]):
                continue
            ys.append(a[1] + A.FOOT_K * (a[1] - k[1]))
    if len(ys) == 2:
        ty = (ys[0] + ys[1]) / 2.0
    elif len(ys) == 1:
        ty = ys[0]
    else:
        ty = b[3]
    return tx, ty


def dump_js():
    """从 index.html 抽出 footPtOf，写成 node 可 require 的模块；顺带写 node 比对脚本。"""
    s = open('index.html', encoding='utf-8').read()
    i = s.index('function footPtOf(p){')
    j = s.index('function footOfOrBottom')
    open('_tmp_foot.js', 'w', encoding='utf-8').write(
        s[i:j] + '\nmodule.exports={footPtOf};\n')
    open('_tmp_foot_cmp.js', 'w', encoding='utf-8').write(
        "const fs=require('fs');\n"
        "const {footPtOf}=require('./_tmp_foot.js');\n"
        "const data=JSON.parse(fs.readFileSync('_tmp_foot_in.json','utf8'));\n"
        "const out={};\n"
        "for(const [k,flat] of Object.entries(data)) out[k]=flat.map(([b,kp])=>footPtOf({bbox:b,kpts:kp}));\n"
        "process.stdout.write(JSON.stringify(out));\n")


def main():
    d = json.load(open(SRC, encoding='utf-8'))
    people = d['people']
    dump_js()

    # ---------- 1. JS vs Python 逐框比对 ----------
    payload = {}
    for key, rows in people.items():
        flat = []
        for r in rows:
            for p in (r[1] or []):
                flat.append([p['bbox'], p.get('kpts')])
        payload[key] = flat
    with open('_tmp_foot_in.json', 'w', encoding='utf-8') as f:
        json.dump(payload, f)

    js = subprocess.run(['node', '_tmp_foot_cmp.js'], capture_output=True, text=True)
    if js.returncode != 0:
        print('node 失败：', js.stderr[:800])
        return
    out = json.loads(js.stdout)

    print('=== 1. JS vs Python 逐框比对（归一化坐标） ===')
    for key in people:
        fl = payload[key]
        jo = out[key]
        mx = 0.0
        bad = 0
        for (bb, kp), jq in zip(fl, jo):
            pq = py_foot(bb, kp)
            dd = max(abs(pq[0] - jq[0]), abs(pq[1] - jq[1]))
            mx = max(mx, dd)
            if dd > 1e-9:
                bad += 1
        print('  %-10s %5d 框 最大差 %.3e（%.4f px @1920）  不一致 %d 个'
              % (key, len(fl), mx, mx * W, bad))

    # ---------- 2. 抖动：新 vs 旧 ----------
    print('\n=== 2. 帧间抖动（同一追踪器口径：按框邻近配对，硬门 0.45 m 之前） ===')
    Hg = None
    try:
        import _t_foot_smooth as FS
        Hg = FS.load_homography() if hasattr(FS, 'load_homography') else None
    except Exception:
        pass

    print('  %-10s %6s %10s %10s %10s %10s' %
          ('变体', '框数', '旧 中位px', '新 中位px', '旧 p95px', '新 p95px'))
    for key, rows in people.items():
        old_d, new_d = [], []
        for i in range(len(rows) - 1):
            a_list = rows[i][1] or []
            b_list = rows[i + 1][1] or []
            for pa in a_list:
                # 取框中心最近的下帧框（避免用脚点自己配对，保持中性）
                ca = ((pa['bbox'][0] + pa['bbox'][2]) / 2, (pa['bbox'][1] + pa['bbox'][3]) / 2)
                best, bd = None, 1e9
                for pb in b_list:
                    cb = ((pb['bbox'][0] + pb['bbox'][2]) / 2, (pb['bbox'][1] + pb['bbox'][3]) / 2)
                    dd = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
                    if dd < bd:
                        bd, best = dd, pb
                if best is None or bd > 0.05:
                    continue
                oa = old_foot(pa['bbox'], pa.get('kpts'))
                ob = old_foot(best['bbox'], best.get('kpts'))
                na = py_foot(pa['bbox'], pa.get('kpts'))
                nb = py_foot(best['bbox'], best.get('kpts'))
                old_d.append(math.hypot(ob[0] - oa[0], ob[1] - oa[1]) * W)
                new_d.append(math.hypot(nb[0] - na[0], nb[1] - na[1]) * W)
        o = np.array(old_d)
        n = np.array(new_d)
        print('  %-10s %6d %10.4f %10.4f %10.4f %10.4f'
              % (key, sum(len(r[1] or []) for r in rows),
                 np.median(o), np.median(n), np.percentile(o, 95), np.percentile(n, 95)))

    # ---------- 3. a 的分布与退化占比 ----------
    print('\n=== 3. a（两踝高度差一半）的分布 / 退化占比 ===')
    for key, rows in people.items():
        av, deg_nokp, deg_one, deg_zero = [], 0, 0, 0
        for r in rows:
            for p in (r[1] or []):
                kp = p.get('kpts')
                if not kp or len(kp) < 17:
                    deg_nokp += 1
                    continue
                al, ar = kp[15], kp[16]
                if al[2] < 0.2 or ar[2] < 0.2:
                    deg_one += 1
                    continue
                a = abs(al[1] - ar[1]) / 2.0 * H
                if a == 0:
                    deg_zero += 1
                av.append(a)
        v = np.array(av) if av else np.array([0.0])
        tot = sum(len(r[1] or []) for r in rows)
        print('  %-10s 有效 %5d/%5d  中位 %5.1f px  p95 %5.1f  p99 %6.1f  最大 %6.1f'
              % (key, len(av), tot, np.median(v), np.percentile(v, 95),
                 np.percentile(v, 99), v.max()))
        print('             退化：无关键点 %d，缺一只踝 %d，两踝完全重合 %d'
              % (deg_nokp, deg_one, deg_zero))

    # ---------- 4. 新旧脚点差 ----------
    print('\n=== 4. 新脚点 − 旧脚点（像素，仅 y 有意义） ===')
    for key, rows in people.items():
        dy = []
        for r in rows:
            for p in (r[1] or []):
                o = old_foot(p['bbox'], p.get('kpts'))
                n = py_foot(p['bbox'], p.get('kpts'))
                dy.append((n[1] - o[1]) * H)
        v = np.array(dy)
        print('  %-10s 中位 %+6.2f px  p05 %+7.2f  p95 %+7.2f  |Δ|>20px 占 %.1f%%'
              % (key, np.median(v), np.percentile(v, 5), np.percentile(v, 95),
                 100.0 * np.mean(np.abs(v) > 20)))

    for f in ('_tmp_foot_in.json', '_tmp_foot.js', '_tmp_foot_cmp.js'):
        try:
            os.remove(f)
        except OSError:
            pass


if __name__ == '__main__':
    main()
