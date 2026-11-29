# -*- coding: utf-8 -*-
"""从 PyInstaller 单文件 exe 中取出 PYZ，导出各模块的可读字符串常量"""
import marshal
import re
import struct
import sys
import zlib

EXE = r'P:\guoxi\SynologyDrive\Desktop\Badminton-Windows-x64\Badminton.exe'
MAGIC = b'MEI\014\013\012\013\016'


def read_archive(buf):
    pos = buf.rfind(MAGIC)
    if pos < 0:
        raise SystemExit('cookie not found')
    pkg_len, toc_off, toc_len, pyver = struct.unpack('!IIII', buf[pos + 8:pos + 24])
    base = pos + 24 - pkg_len
    toc = buf[base + toc_off: base + toc_off + toc_len]
    i = 0
    entries = []
    while i < len(toc):
        (elen,) = struct.unpack('!I', toc[i:i + 4])
        j = i + 4
        off, clen, ulen = struct.unpack('!III', toc[j:j + 12])
        cflag = toc[j + 12]
        typ = chr(toc[j + 13])
        name = toc[j + 14:i + elen].rstrip(b'\0').decode('utf8', 'replace')
        entries.append((name, typ, base + off, clen, ulen, cflag))
        i += elen
    return entries, pyver


def utf8_strings(data, minlen=3):
    out = []
    pat = re.compile(rb'(?:[\xe2-\xef][\x80-\xbf]{2}|[\x20-\x7e/]|[\xc2-\xdf][\x80-\xbf]){%d,}' % minlen)
    for m in pat.finditer(data):
        try:
            s = m.group().decode('utf8')
        except UnicodeDecodeError:
            continue
        if re.search(r'[\u4e00-\u9fff]', s) or re.search(r'[a-z_]{4}', s):
            out.append(s)
    return out


def main():
    buf = open(EXE, 'rb').read()
    entries, pyver = read_archive(buf)
    print('pyver=%d entries=%d' % (pyver, len(entries)))
    pyz = [e for e in entries if e[1] == 'z']
    print('pyz entries:', [(e[0], e[3]) for e in pyz])
    if not pyz:
        return
    name, typ, off, clen, ulen, cflag = pyz[0]
    blob = buf[off:off + clen]
    if cflag:
        blob = zlib.decompress(blob)
    print('pyz payload', len(blob))
    magic = blob[:4]
    toc_pos = struct.unpack('!i', blob[8:12])[0]
    toc = marshal.loads(blob[toc_pos:])
    print('modules in pyz:', len(toc))
    lines = []
    for nm, (t, pos, ln) in toc:
        data = blob[pos:pos + ln]
        try:
            data = zlib.decompress(data)
        except Exception:
            continue
        if nm.split('.')[0] not in ('badminton', 'ffmpeg_setup'):
            continue
        ss = utf8_strings(data)
        lines.append('=== %s (%d bytes) ===' % (nm, len(data)))
        for s in ss:
            if len(s) < 2:
                continue
            lines.append(s)
        print('module %s -> %d strings' % (nm, len(ss)))
    open(r'P:\tracknet\app_strings.txt', 'w', encoding='utf-8').write('\n'.join(lines))


if __name__ == '__main__':
    main()
