# -*- coding: utf-8 -*-
"""扫描 exe 内的 zlib 流并解压，导出可读字符串（含中文），用于只读分析"""
import re
import sys
import zlib

EXE = r'P:\guoxi\SynologyDrive\Desktop\Badminton-Windows-x64\Badminton.exe'
STR_RE = re.compile(
    rb'(?:[\xe4-\xe9][\x80-\xbf]{2}|[\xc2-\xdf][\x80-\xbf]|[\x20-\x7e]){4,}')


def scan_strings(data, limit=1000000):
    out = []
    for m in STR_RE.finditer(data):
        try:
            s = m.group().decode('utf8')
        except UnicodeDecodeError:
            continue
        if re.search(r'[\u4e00-\u9fff]', s) or re.match(r'^[A-Za-z_.][\w .()/:%\-]{5,}$', s):
            out.append(s)
        if len(out) > limit:
            break
    return out


def try_zlib(buf, pos, maxout=80 * 1024 * 1024):
    try:
        d = zlib.decompressobj(15 + 32)
        out = d.decompress(buf[pos:pos + 4 * 1024 * 1024], maxout)
        if len(out) > 200:
            return out
    except Exception:
        return None
    return None


def main():
    buf = open(EXE, 'rb').read()
    n = len(buf)
    blobs = []
    i = 0
    while i < n - 2:
        if buf[i] == 0x78 and buf[i + 1] in (0x01, 0x5E, 0x9C, 0xDA):
            out = try_zlib(buf, i)
            if out:
                blobs.append((i, out))
                i += 16
                continue
        i += 1
    print('zlib blobs: %d  sizes: %s' % (len(blobs), [len(b) for _, b in blobs][:20]))

    # 第二层：PYZ 内部再解
    inner = []
    for off, b in blobs:
        if b[:4] == b'PYZ\0':
            print('PYZ found at', off, 'size', len(b))
            j = 12
            while j < len(b) - 2:
                if b[j] == 0x78 and b[j + 1] in (0x01, 0x5E, 0x9C, 0xDA):
                    o2 = try_zlib(b, j, 40 * 1024 * 1024)
                    if o2:
                        inner.append((j, o2))
                        j += 16
                        continue
                j += 1
            print('inner zlib blobs:', len(inner))

    lines = []
    for off, b in blobs:
        ss = scan_strings(b)
        lines.append('### outer blob @%d (%d bytes, %d strings)' % (off, len(b), len(ss)))
        lines += ss
    for k, (off, b) in enumerate(inner):
        ss = scan_strings(b)
        has_cjk = sum(1 for s in ss if re.search(r'[\u4e00-\u9fff]', s))
        lines.append('### inner blob #%d @%d (%d bytes, %d strings, cjk=%d)' % (k, off, len(b), len(ss), has_cjk))
        lines += ss
    open(r'P:\tracknet\app_strings.txt', 'w', encoding='utf-8').write('\n'.join(lines))
    print('written, total lines', len(lines))


if __name__ == '__main__':
    main()
