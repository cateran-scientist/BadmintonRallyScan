import pickle, numpy as np
d=pickle.load(open('sig/run_cur.pkl','rb'))
print(type(d))
if isinstance(d,dict):
    for k,v in d.items():
        if isinstance(v,(list,tuple)):
            print(k, len(v), (v[:3] if len(v) else None))
        elif isinstance(v,np.ndarray):
            print(k, 'ndarray', v.shape, v.dtype, v[:3] if v.ndim==1 else '')
        else:
            print(k, type(v), v)
