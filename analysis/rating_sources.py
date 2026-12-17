"""Sensitivity to chart versus dictionary ratings on exactly the same 3,407 translation links."""
from robust import *
from scipy.sparse import load_npz
def main():
    terms=linked()
    lower=[{r[0]:float(r[2]) for r in readlex(url)} for url in LEX[::-1]]
    first=[{norm(r[0]):float(r[2]) for r in reversed(readlex(url))} for url in LEX[::-1]]
    values={k:np.array([[lookup[j].get(t[j],lex[j][t[j]]) for j in (0,1)] for t in terms])
           for k,lookup in [('chart',links),('last',lex),('lowercase_if_available',lower),('first',first)]}
    out=[]
    for l in ('en','es','news','flores'):
        m=load_npz(WORK/(l+'_counts.npz'))
        for k,v in values.items():
            for n in [0,5]:
                x=m[:,n:]
                totals=x.sum(axis=1).A1
                idx=totals.reshape(-1,2).min(axis=1)>=5
                scores=(x@v[n:])/np.maximum(1,totals)[:,None]
                own=(scores[::2,0]-scores[1::2,1])[idx]
                share=(scores[::2]-scores[1::2]).mean(axis=1)[idx]
                out.append(dict(corpus=l,rule=k,removed=n,n=len(share),own=own.mean(),shared=share.mean()))
    table('rating_sources.csv',out)
if __name__=='__main__':
    main()
