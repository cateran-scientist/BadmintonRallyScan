"""从 index.html 抽出所有内联 <script>，拼成临时 JS 让 node --check 做语法校验。

只读 index.html，写 _t_check.js（临时产物）。
用法：python _t_jscheck.py
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
html = (ROOT / 'index.html').read_text(encoding='utf-8')

blocks = re.findall(r'<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>', html, re.S)
js = '\n;\n'.join(blocks)
out = ROOT / '_t_check.js'
out.write_text(js, encoding='utf-8')

print('script 块数 %d，合计 %d 行' % (len(blocks), js.count('\n') + 1))

r = subprocess.run(['node', '--check', str(out)], capture_output=True, text=True)
if r.returncode == 0:
    print('语法 OK')
else:
    print('语法错误：')
    print((r.stderr or r.stdout)[:3000])
sys.exit(r.returncode)
