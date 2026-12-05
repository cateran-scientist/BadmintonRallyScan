# -*- coding: utf-8 -*-
import json

st = json.load(open(r'P:\tracknet\app_state.json', encoding='utf-8'))
d = st['p:\\tracknet\\annot.mp4']
for k in ('landings', 'hits', 'hits_audible', 'auto_hits', 'neg_hits'):
    v = d.get(k)
    print(k, type(v).__name__, len(v) if hasattr(v, '__len__') else v)
    if isinstance(v, list) and v and len(str(v[0])) < 200:
        print('   ', v[:20])
print('auto keys', list((d.get('auto') or {}).keys())[:10] if isinstance(d.get('auto'), dict) else type(d.get('auto')))
print('viewStart', d.get('viewStart'), 'viewSpan', d.get('viewSpan'), 'time', d.get('time'))
