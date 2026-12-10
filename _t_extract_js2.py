# 从 index.html 原样抽出追踪相关函数，生成 _t_track_extract.js（只读 index.html，不改它）
# 2026-12-08 改版：footOfOrBottom 已删、补 courtEdgeDist（relink 用），顶层常量按正则原样抄。
import re, io

SRC = 'index.html'
lines = open(SRC, encoding='utf-8').read().split('\n')

NAMES = ['footPtOf', 'kfClampAxis', 'kfNew', 'kfPredict',
         'kfInnovate', 'kfUpdate', 'hungarian', 'boxContRatio', 'courtEdgeDist',
         'poseTorso', 'poseSkelSame', 'dedupPoseFrame', 'poseFootOf', 'trackRows']

CONSTS = ['COURT_W', 'COURT_L', 'FOOT_K', 'OCC_CONT', 'RELINK_JUMP_MAX', 'RELINK_VMAX',
          'DEDUP_CMIN', 'DEDUP_CONT', 'DEDUP_TRANS', 'DEDUP_SHAPE', 'FOOT_TORSO_K', 'COR_BETA']


def grab(name):
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith('function %s(' % name):
            start = i
            break
    if start is None:
        raise SystemExit('not found: ' + name)
    depth = 0
    out = []
    for i in range(start, len(lines)):
        ln = lines[i]
        out.append(ln)
        depth += ln.count('{') - ln.count('}')
        if depth == 0 and i > start:
            return '\n'.join(out)
    raise SystemExit('unbalanced: ' + name)


buf = io.StringIO()
buf.write('// 自动生成：从 index.html 原样抽取（_t_extract_js2.py），不要手改\n')
written = set()
for c in CONSTS:
    hit = [ln for ln in lines
           if ln.startswith('const ') and re.search(r'\b%s\s*=' % c, ln)]
    if not hit:
        raise SystemExit('const not found: ' + c)
    ln = hit[0].split('/*')[0].rstrip()
    if ln not in written:          # COURT_W / COURT_L 在同一行，只写一次
        written.add(ln)
        buf.write(ln + '\n')
# 卡尔曼常量 + mat3mul：从 'const KF_F =' 到 mat3mul 函数结尾
s = next(i for i, ln in enumerate(lines) if ln.startswith('const KF_F ='))
m0 = next(i for i, ln in enumerate(lines) if ln.startswith('function mat3mul('))
depth, e = 0, None
for i in range(m0, len(lines)):
    depth += lines[i].count('{') - lines[i].count('}')
    if depth == 0 and i > m0:
        e = i
        break
buf.write('\n' + '\n'.join(lines[s:e + 1]) + '\n')
for n in NAMES:
    buf.write('\n' + grab(n) + '\n')
buf.write('\nmodule.exports = {%s};\n' % ', '.join(NAMES))
open('_t_track_extract.js', 'w', encoding='utf-8').write(buf.getvalue())
print('wrote _t_track_extract.js', len(buf.getvalue()), 'bytes')
