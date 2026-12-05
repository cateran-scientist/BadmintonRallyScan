# -*- coding: utf-8 -*-
"""按「有人标击球的区间」重新评估 + 机标拍 vs 球落标注"""
import json, numpy as np, collections
st=json.load(open('app_state.json',encoding='utf-8'))
k=[x for x in st if x.lower().endswith('annot.mp4')][0]
v=st[k]
def ts(lst):
    o=[]
    for h in (lst or []):
        if isinstance(h,(list,tuple)): o.append(float(h[0]))
        elif isinstance(h,dict): o.append(float(h.get('t',h.get('time',0))))
        else: o.append(float(h))
    return sorted(o)
H=np.array(ts(v.get('hits'))); A=np.array(ts(v.get('auto_hits')))
L=np.array(ts(v.get('landings')))
R=sorted((float(r[0]),float(r[1])) for r in (v.get('manual') or []))
G=[(float(g['start']),float(g['end'])) for g in (v.get('auto') or [])]

def ev(name,H,A,G,R,lo,hi):
    Hh=H[(H>=lo)&(H<=hi)]
    mask=np.ones(len(A),bool)
    inr=0
    for s,e in R:
        if e<lo or s>hi: continue
        mask &= ~((A>=s)&(A<=e))
    Ai=A[mask]
    # 只在有真值的人标回合内算精确
    inh=[]; matched=0
    for s,e in R:
        if e<lo or s>hi: continue
        ins=A[(A>=s)&(A<=e)]
        inh.extend(ins)
        matched+=sum(1 for a in ins if len(Hh) and np.min(np.abs(Hh-a))<=0.35)
    inh=np.array(inh)
    rec=float(np.mean([np.min(np.abs(A-h))<=0.35 for h in Hh])) if len(Hh) else 0
    prec=float(np.mean([np.min(np.abs(Hh-a))<=0.35 for a in inh])*1.0) if (len(inh) and len(Hh)) else 0
    print('%s  人标拍 %d  机标拍(有真值回合内) %d  匹配 %d  检测率 %.1f%%  精确 %.1f%%'
          % (name,len(Hh),len(inh),matched,100*rec,100*prec))

print('=== 只看有真值的区间（人标击球 7.3~172.9）===')
ev('全片',H,A,G,R,0,600)
ev('0-180s',H,A,G,R,0,180)
print()
print('=== 后半段（无击球真值）===')
A2=A[A>175]
print('  175~600s 机标拍 %d  平均间隔 %.2fs  密度 %.1f 拍/分钟'
      % (len(A2), np.median(np.diff(A2)), len(A2)/((600-175)/60)))
inr2=0
for s,e in R:
    if e<175: continue
    inr2+=int(((A>=s)&(A<=e)).sum())
print('  其中落在人工回合区间内 %d (%.0f%%)，回合外 %d' % (inr2,100*inr2/max(1,len(A2)),len(A2)-inr2))

print('\n=== 球落标注 vs 机标拍 ===')
print('  球落 %d 个: %s' % (len(L), [round(x,1) for x in L[:20]]))
if len(L):
    for tol in (0.35,0.6,1.0):
        m=sum(1 for l in L if len(A) and np.min(np.abs(A-l))<=tol)
        print('  球落 ±%.2fs 内有机标拍: %d/%d' % (tol,m,len(L)))
    # 反向：机标拍有多少贴着球落
    near=sum(1 for a in A if len(L) and np.min(np.abs(L-a))<=0.6)
    print('  机标拍中 距最近球落≤0.6s 的: %d/%d (%.0f%%)' % (near,len(A),100*near/max(1,len(A))))

print('\n=== 回合段对比 ===')
print('  人工回合 %d 个，跨度 %.1f~%.1f' % (len(R),R[0][0],R[-1][1]))
print('  机标段 %d 个，跨度 %.1f~%.1f' % (len(G),G[0][0],G[-1][1]))
gl=[(e-s) for s,e in G]; rl=[(e-s) for s,e in R]
print('  人工回合时长 中位 %.1fs 最大 %.1f' % (np.median(rl),max(rl)))
print('  机标段时长   中位 %.1fs 最大 %.1f' % (np.median(gl),max(gl)))
# 被合并的回合：哪些机标段吃了多个回合
for gi,(s,e) in enumerate(G):
    ovs=[(r2,r) for r2,r in enumerate(R) if min(e,r[1])-max(s,r[0])>=0.45]
    if len(ovs)>=2:
        print('  机标段#%d %.1f-%.1f 吃掉了 %d 个人工回合: %s' % (gi,s,e,len(ovs),[ (round(r[0]),round(r[1])) for r in ovs]))
