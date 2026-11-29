import json, pickle, os
state_p = r'P:/tracknet/app_state.json'
st = json.load(open(state_p, encoding='utf-8'))
d = pickle.load(open('sig/run_cur.pkl','rb'))
hits = [[round(float(t),2), round(float(s),2)] for t,s in d['core']]
hits.sort()
k = [k for k,v in st.items() if isinstance(v,dict) and os.path.normcase(v.get('path',''))==os.path.normcase(r'P:/tracknet/annot.mp4')]
print('keys', k)
ent = st[k[0]]
ent['auto_hits'] = hits
json.dump(st, open(state_p,'w',encoding='utf-8'), ensure_ascii=False, indent=1)
print('写入 auto_hits', len(hits), hits[:5], 'auto n', len(ent.get('auto') or []))
