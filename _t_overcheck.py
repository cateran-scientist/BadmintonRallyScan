# -*- coding: utf-8 -*-
"""过检归因：机标 340 拍 vs 人标 51 拍，虚报集中在哪？"""
import json, numpy as np, collections
st=json.load(open('app_state.json',encoding='utf-8'))
k=[x for x in st if x.lower().endswith('annot.mp4')][0]
v=st[k]
H=sorted((float(h[0]) if isinstance(h,(list,tuple)) else (float(h.get('t',h.get('time',0))) if isinstance(h,dict) else float(h))) for h in (v.get('hits') or []))
A=sorted((float(h[0]) if isinstance(h,(list,tuple)) else (float(h.get('t',h.get('time',0))) if isinstance(h,dict) else float(h))) for h in (v.get('auto_hits') or []))
R=sorted((float(r[0]),float(r[1])) for r in (v.get('manual') or []))
A=np.array(A); H=np.array(H)
print('人标拍 %d  人工回合 %d  机标拍 %d' % (len(H),len(R),len(A)))
print('人标拍时间跨度: %.1f~%.1f   回合跨度: %.1f~%.1f' % (H.min(),H.max(),R[0][0],R[-1][1]))
# 人标拍密度
print('\n[人标密度] 每 30s 桶内人标拍数:')
b=collections.Counter((h//30)*30 for h in H)
print('  ', {int(k2):int(b.get(k2,0)) for k2 in sorted(set(list(b.keys())+[x*30 for x in range(0,600,30)]))})
print('[机标密度] 每 30s 桶内机标拍数:')
b2=collections.Counter((a//30)*30 for a in A)
print('  ', {int(k2):int(b2.get(k2,0)) for k2 in sorted(set(list(b2.keys())+[x*30 for x in range(0,600,30)]))})

# 逐回合：区间内机标拍数 vs 人标拍数
print('\n[逐回合] 人工回合 | 人标拍 | 机标拍 | 其中匹配 | 区间外机标拍')
inr=0; outr=0; matched=0
for (s,e) in R:
    ins=A[(A>=s)&(A<=e)]
    hin=[h for h in H if s<=h<=e]
    m=sum(1 for a in ins if np.min(np.abs(H-a))<=0.35)
    inr+=len(ins); matched+=m
    print('  %7.1f-%7.1f | %4d | %5d | %5d' % (s,e,len(hin),len(ins),m))
outr=len(A)-inr
print('\n合计: 区间内机标 %d（匹配 %d，虚报 %d）  区间外机标 %d' % (inr,matched,inr-matched,outr))

# 间隔分布
d=np.diff(A)
print('\n[机标拍间隔] n=%d 中位 %.2f  最小 %.2f' % (len(d),np.median(d),d.min()))
print('  <0.35s: %d   0.35-0.6: %d   0.6-1.0: %d   1.0-1.5: %d   1.5-2.2: %d   >2.2: %d'
      % ((d<0.35).sum(), ((d>=0.35)&(d<0.6)).sum(), ((d>=0.6)&(d<1.0)).sum(),
         ((d>=1.0)&(d<1.5)).sum(), ((d>=1.5)&(d<=2.2)).sum(), (d>2.2).sum()))
print('  间隔直方(0.1s):', collections.Counter((np.round(d,1)*10).astype(int)).most_common(12))
