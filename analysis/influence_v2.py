"""With --source use robust.py counts. Default uses no text and no network."""
from pathlib import Path
import sys,os,csv,math
import numpy as np
os.chdir(Path(__file__).resolve().parent)
def save(n,rows):
 with open(n+'.csv','w',encoding='utf8',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
scores=[];subs=[];singles=[];effects=[]
if '--source' in sys.argv:
 from robust import linked,WORK
 from scipy.sparse import load_npz
 v=linked()
 assert len(v)==3407
 print(v[:5])
 L=np.array([a[2:] for a in v]);mid=L.mean(axis=1)
 names=['/'.join(q[:2])for q in v]
 assert names[:5]==['de/of','que/that','en/in','no/not','por/by']
for i,lab in enumerate(['en','es','news','flores']):
 file=lab+'_components.npz'
 if '--source' in sys.argv:
    ma=load_npz(WORK/(lab+'_counts.npz')).tocsr()
    days=np.load(WORK/(lab+'_base.npz'))['day']
    cnt=ma[:,:5].toarray().reshape(-1,2,5)
    N=ma.sum(axis=1).A.ravel().reshape(-1,2)
    sel=(N-cnt.sum(2)).min(1)>=5
    U=(ma@mid).reshape(-1,2)
    V=np.stack([ma[j::2]@L[:,j]for j in [0,1]],1)
    drop=np.zeros((2,len(mid)))
    for j in [0,1]:
        co=ma[j::2][sel].tocoo();n=N[sel,j];x=co.data;ix=co.row
        assert (n[ix]>x).all()
        for r,(s,ratings) in enumerate([(U,mid),(V,L[:,j])]):
            delta=x*(s[sel,j][ix]/n[ix]-ratings[co.col])/(n[ix]-x)
            drop[r]+=(-1)**j*np.bincount(co.col,weights=delta,minlength=len(v))/sel.sum()
    for k in range(len(mid)):
        singles.append(dict(corpus=lab,index=k+1,shared_change=drop[0,k],separate_change=drop[1,k]))
    np.savez_compressed(file,cnt=cnt[sel],N=N[sel],S=U[sel],V=V[sel],groups=days[sel],names=names[:5],mid=mid[:5],ratings=L[:5])
 d=np.load(file);cnt,N,S,V,groups,names,mu,rates=[d[x]for x in ('cnt','N','S','V','groups','names','mid','ratings')]
 def contrast(z):return z[:,0]-z[:,1]
 y=[];orig=[]
 for m in range(32):
    mask=np.array([int((m>>i)&1)for i in range(5)])
    k=N-cnt@mask
    a=contrast((S-cnt@(mu*mask))/k)
    b=contrast((V-(cnt*rates.T*mask).sum(2))/k)
    y.append(a);orig.append(b)
    subs.append(dict(corpus=lab,mask=m,omit=' '.join(names[mask.astype(bool)]) or 'none',n=len(a),shared=a.mean(),separate=b.mean()))
 base,last,own=y[0],y[-1],orig[0]
 target=next(row for row in csv.DictReader(open('stress.csv')) if row['corpus']==lab and row['drop']=='5' and row['measure']=='change')
 assert len(base)==int(target['n']) and abs((last-base).mean()-float(target['mean']))<1e-10
 share=[]
 for j in range(5):
    a=sum((y[m+(1<<j)]-y[m])/(5*math.comb(4,m.bit_count())) for m in range(32) if not m&(1<<j))
    share.append(a)
 assert np.max(abs(sum(share)-(last-base)))<1e-10
 pos=lambda x:x>1e-10
 neg=lambda x:x< -1e-10
 n=len(base)
 arr=np.column_stack([base,own,last,*(share),pos(own)&neg(base),neg(own)&pos(base),neg(base)&pos(last),pos(base)&neg(last),pos(last-base),pos(own)&neg(base)&pos(last)])
 unique,h=np.unique(groups,return_inverse=True);num=np.zeros((len(unique),arr.shape[1]))
 np.add.at(num,h,arr)
 den=np.bincount(h)
 rng=np.random.default_rng(171226+i);draw=[]
 for it in range(40):
    h1=rng.integers(0,len(den),(100,len(den)))
    draw.append(num[h1].sum(1)/den[h1].sum(1)[:,None])
 bs=np.vstack(draw)
 mat=arr.mean(0);u=list(mat)+[-mat[0]/(mat[1]-mat[0])]
 bs=np.column_stack((bs,-bs[:,0]/(bs[:,1]-bs[:,0])))
 for j,key in enumerate(['shared','separate','after',*names,'own_pos_to_neg','own_neg_to_pos','remove_neg_to_pos','remove_pos_to_neg','gain','double_flip','threshold']):
    lo,hi=np.quantile(bs[:,j],[.025,.975])
    effects.append(dict(corpus=lab,measure=key,n=n,count=int(round(n*u[j])) if 8<=j<=13 else '',value=u[j],low=lo,high=hi))
 print(lab,n,np.round(u,4))
if singles:save('all_singles',singles)
save('attribution',effects);save('subset32',subs)
for i,lab in enumerate(['en','es','news','flores']):
 a=[q for q in csv.DictReader(open('all_singles.csv')) if q['corpus']==lab]
 t=[q for q in subs if q['corpus']==lab]
 z=np.array([float(q['shared_change']) for q in a]);w=np.array([float(q['separate_change']) for q in a])
 assert np.allclose([t[2**j]['shared']-t[0]['shared'] for j in range(5)],z[:5])
 print(lab,'single reversals',np.where(z+t[0]['shared']>0)[0]+1,'max',z.argmax()+1,z.max(),'separate flips',sum(w+t[0]['separate']<0),'subsets pos',sum(q['shared']>0 for q in t),'two',t[3]['shared'])
