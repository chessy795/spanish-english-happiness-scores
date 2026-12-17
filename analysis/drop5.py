"""Reviewer check. Remove the same five links from the full dictionaries without assigning shared ratings."""
from robust import *
from scipy.sparse import load_npz
def main():
    terms=linked()[:5]
    out=[]
    for l in ['en','es','news','flores']:
        raw=np.load(WORK/(l+'_base.npz'))['raw']
        m=load_npz(WORK/(l+'_counts.npz'))[:,:5].toarray()
        counts=m.reshape(len(raw),2,5)
        values=np.array([[lex[j][t[j]] for t in terms] for j in [0,1]])
        remaining=raw[:,:,1]-counts.sum(axis=2)
        assert remaining.min()>=5
        clean=(raw[:,:,2]*raw[:,:,1]-(counts*values).sum(axis=2))/remaining
        before=raw[:,0,2]-raw[:,1,2]
        after=clean[:,0]-clean[:,1]
        np.savez_compressed(OUT/(l+'_raw5.npz'),after=after,minimum=remaining.min(axis=1))
        out.append(dict(corpus=l,n=len(raw),raw=before.mean(),after=after.mean(),
                        change=(after-before).mean(),min_rated=remaining.min(),both_at_least20=int((remaining.min(axis=1)>=20).sum())))
    table('raw5.csv',out)
if __name__=='__main__':
    main()
