import json
s=json.load(open(r'P:/tracknet/app_state.json',encoding='utf-8'))
for k,v in s.items():
    if isinstance(v,dict):
        print(k)
        print('  hits', len(v.get('hits') or []), (v.get('hits') or [])[:8])
        print('  auto_hits', len(v.get('auto_hits') or []))
        print('  manual', len(v.get('manual') or []), 'auto', len(v.get('auto') or []))
