import json, subprocess, sys
def run(qs):
    out = subprocess.run(['node', 'cdp.mjs', 'http://127.0.0.1:8899/t.html?' + qs],
                         capture_output=True, text=True, timeout=180).stdout.strip().split('\n')[-1]
    d = json.loads(out)
    if 'error' in d: print(qs, 'ERR', d); return
    ch = d['changes']; gaps = d['gaps']
    span = (ch[-1] - ch[0]) if len(ch) > 1 else 0
    rate = (len(ch) - 1) / span * 1000 if span else 0
    print('%-46s 变化次数=%2d  间隔=%s  实际 %.2f 帧/秒' % (
        qs, len(ch), ','.join(str(g) for g in gaps), rate))
for qs in sys.argv[1:]:
    run(qs)
