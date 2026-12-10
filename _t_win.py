import json, sys
T=json.load(open('sig/pose_tracks_ylp640_256.json',encoding='utf-8'))['rows']
L=json.load(open('labels/identity_labels_ylp640_256.json',encoding='utf-8'))
data=L.get('data') or L
names=data['names']; assign={int(k):v for k,v in data['assign'].items()}
HI=json.load(open('_t_hi.json',encoding='utf-8')); H=HI['Hg']; SC=HI['SC']
def applyH(x,y):
    d=H[2][0]*x+H[2][1]*y+H[2][2]
    if not d: return None
    return ((H[0][0]*x+H[0][1]*y+H[0][2])/d*SC[0],(H[1][0]*x+H[1][1]*y+H[1][2])/d*SC[1])
def who_of(i,f):
    for s in assign.get(i,()):
        if s['f0']<=f<=s['f1']: return s['who']
    return None
a,b=int(sys.argv[1]),int(sys.argv[2])
for r in T:
    f=int(round(r['t']*30))
    if not (a<=f<=b): continue
    out=[]
    for d in sorted(r['dets'], key=lambda z:z['id']):
        bb=d['bbox']; kp=d['kpts']
        xs=[kp[j][0] for j in (5,6,11,12) if kp[j][2]>0.2]
        tx=sum(xs)/len(xs) if len(xs)>=2 else (bb[0]+bb[2])/2
        ay=[kp[j][1] for j in (15,16) if kp[j][2]>=0.2]
        q=applyH(tx*640,(bb[3]-(abs(ay[0]-ay[1])/2 if len(ay)==2 else 0.0))*360)
        w=who_of(d['id'],f)
        out.append('#%d %s (%.1f,%.1f) h=%.0f s=%.2f'%(d['id'], names[w] if w is not None and w>=0 else ('未归' if w==-1 else '无'), q[0],q[1],(bb[3]-bb[1])*360,d['score']))
    print('%4d %5.2fs %s'%(f,f/30,' | '.join(out)))
