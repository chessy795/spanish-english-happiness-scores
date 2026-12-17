"""Exact extreme-word threshold of Figure 4, tested on existing records and on pooled tokens."""
from robust import *
def lens(l):
    original=np.load(WORK/(l+'_base.npz'))
    empty=[]
    totals=np.zeros((2,2))
    valid=[]
    for k,(a,b) in (flores() if l=='flores' else reads(l,Counter())):
        if not b or not .5<=len(a)/len(b)<=2:
            continue
        sc=[[lex[j][t] for t in w if t in lex[j]] for j,w in enumerate((a,b))]
        if min(map(len,sc))<20:
            continue
        tail=[[v for v in z if v<=3 or v>=7] for z in sc]
        for j in [0,1]:
            totals[j,0]+=sum(tail[j])
            totals[j,1]+=len(tail[j])
        valid.append([len(tail[0]),len(tail[1]),sum(tail[0]),sum(tail[1])])
    assert len(valid)==len(original['day'])
    np.savez_compressed(OUT/(l+'_extremes.npz'),counts=np.array(valid))
    print(l,totals[:,0]/totals[:,1],len(valid),flush=True)
if __name__=='__main__':
    for name in ['flores','news','es','en']:
        lens(name)
