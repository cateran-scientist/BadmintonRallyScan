import json, os
s=json.load(open(r'P:/tracknet/app_state.json',encoding='utf-8'))
k=[k for k,v in s.items() if isinstance(v,dict) and os.path.normcase(v.get('path',''))==os.path.normcase(r'P:/tracknet/annot.mp4')][0]
m=sorted(s[k]['manual'])
print(len(m))
for i,(a,b) in enumerate(m):
    flag=''
    if i and a < m[i-1][1]:
        flag=' <-- 与前一个重叠 %.1fs' % (m[i-1][1]-a)
    print('%2d  %7.2f - %7.2f  (%.2fs)%s' % (i+1,a,b,b-a,flag))
