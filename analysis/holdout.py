from robust import *
from scipy.sparse import load_npz

def measure(l,valid):
    base=np.load(WORK/(l+'_base.npz'))
    x=load_npz(WORK/(l+'_counts.npz'))
    d=base['day']
    raw=base['raw']
    v=np.array([p[2:] for p in valid])
    overall=[]
    data={'group':d,'input':base['inputs'],'raw':raw[:,0,2]-raw[:,1,2],
          'es_n':raw[:,0,0],'en_n':raw[:,1,0],'es_rated':raw[:,0,1],'en_rated':raw[:,1,1]}
    for n in (0,1,2,5,10,20,50,100,-1):
        m=x.copy() if n<0 else x[:,n:]
        if n<0:
            m.data.fill(1)
        cnt=m.sum(axis=1).A1
        scores=(m@v[max(n,0):])/np.maximum(1,cnt)[:,None]
        g,h=scores[::2],scores[1::2]
        label='type' if n<0 else str(n)
        data['keep_'+label]=(cnt[::2]>=5)&(cnt[1::2]>=5)
        data['es_linked_'+label]=cnt[::2]
        data['en_linked_'+label]=cnt[1::2]
        data['own_'+label]=g[:,0]-h[:,1]
        data['both_es_'+label]=g[:,0]-h[:,0]
        data['both_en_'+label]=g[:,1]-h[:,1]
        data['shared_'+label]=(g-h).mean(axis=1)
        data['rating_'+label]=(g[:,0]+h[:,0]-g[:,1]-h[:,1])/2
        assert np.allclose(data['own_'+label],data['shared_'+label]+data['rating_'+label])
    # Only document-level numerical contrasts and counts leave private storage.
    np.savez_compressed(OUT/(l+'_numeric.npz'),**data)

if __name__=='__main__':
    valid=linked()
    table('deletions.csv',[dict(rank=i+1,spanish=p[0],english=p[1],es_score=p[2],en_score=p[3]) for i,p in enumerate(valid[:100])])
    for name in ('flores','news','es','en'):
        if (WORK/(name+'_base.npz')).exists():
            measure(name,valid)
