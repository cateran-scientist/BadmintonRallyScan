# -*- coding: utf-8 -*-
"""把 index.html 里的 <script> 抽出来，交给 node --check 做语法检查。"""
import os
import re
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
html = open(os.path.join(here, 'index.html'), encoding='utf-8').read()
m = re.search(r'<script>\s*(.*?)\s*</script>', html, re.S)
if not m:
    print('没找到 <script>')
    sys.exit(2)
js = m.group(1)
out = os.path.join(here, '_t_syntax_tmp.js')
open(out, 'w', encoding='utf-8').write(js)
try:
    r = subprocess.run(['node', '--check', out], capture_output=True, text=True)
    print(r.stdout.strip())
    print(r.stderr.strip())
    print('exit', r.returncode, 'lines', js.count('\n') + 1)
    sys.exit(r.returncode)
finally:
    try:
        os.remove(out)
    except OSError:
        pass
