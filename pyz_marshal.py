# -*- coding: utf-8 -*-
"""尝试反序列化 badminton.py 的 code object 并输出常量/阈值"""
import dis
import marshal
import types
import zlib

EXE = r'P:\guoxi\SynologyDrive\Desktop\Badminton-Windows-x64\Badminton.exe'


def blobs(buf):
    n = len(buf)
    i = 0
    while i < n - 2:
        if buf[i] == 0x78 and buf[i + 1] in (0x01, 0x5E, 0x9C, 0xDA):
            try:
                d = zlib.decompressobj(15 + 32)
                out = d.decompress(buf[i:i + 4 * 1024 * 1024], 80 * 1024 * 1024)
                if len(out) > 200:
                    yield i, out
                    i += 16
                    continue
            except Exception:
                pass
        i += 1


def walk(co, depth=0, out=None):
    if out is None:
        out = []
    if isinstance(co, types.CodeType):
        for c in co.co_consts:
            if isinstance(c, types.CodeType):
                out.append('  ' * depth + 'FN %s(args=%d, line=%s)' % (c.co_name, c.co_argcount, c.co_firstlineno))
                walk(c, depth + 1, out)
            elif isinstance(c, (int, float)) and not isinstance(c, bool):
                out.append('  ' * depth + '  num %r  (in %s)' % (c, co.co_name))
            elif isinstance(c, str) and len(c) < 80:
                out.append('  ' * depth + '  str %r  (in %s)' % (c, co.co_name))
    return out


buf = open(EXE, 'rb').read()
targets = {}
for off, b in blobs(buf):
    if b'badminton.py' in b or b'badminton_gui.py' in b:
        targets[off] = b
print('targets', list(targets))

for off, b in targets.items():
    try:
        co = marshal.loads(b)
    except Exception as e:
        print('marshal fail at', off, e)
        continue
    print('=== blob @%d -> %s ===' % (off, getattr(co, 'co_filename', '?')))
    try:
        txt = '\n'.join(walk(co))
        open(r'P:\tracknet\app_consts_%d.txt' % off, 'w', encoding='utf-8').write(txt)
        print('consts written, lines', txt.count('\n'))
    except Exception as e:
        print('walk fail', e)
