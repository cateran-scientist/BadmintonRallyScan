import json
s = json.load(open(r'P:\tracknet\app_state.json', encoding='utf-8'))
f = list(s.values())[1]
m = f['manual']
print('manual n', len(m))
print('60-80:', [x for x in m if 60 < x[0] < 80])
a = f['auto']
print('auto n', len(a))
print('detUntil', f['detectedUntil'], 'time', f['time'])
print('auto 60-80:', [(round(g['start'],2), round(g['end'],2)) for g in a if 55 < g['start'] < 85])
