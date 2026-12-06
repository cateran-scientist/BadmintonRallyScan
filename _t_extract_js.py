# 从 index.html 原样抽出追踪相关函数，生成 _t_track_extract.js（只读 index.html，不改它）
import re, io

SRC = 'index.html'
lines = open(SRC, encoding='utf-8').read().split('\n')

NAMES = ['footPtOf', 'footOfOrBottom', 'kfClampAxis', 'kfNew', 'kfPredict',
         'kfInnovate', 'kfUpdate', 'hungarian', 'boxContRatio', 'trackRows']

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
buf.write('// 自动生成：从 index.html 原样抽取（_t_extract_js.py），不要手改\n')
buf.write('const FOOT_K = 0.46;\nconst OCC_CONT = 0.20;\n')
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
