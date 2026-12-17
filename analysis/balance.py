"""Tabulate how much of each version enters the word-pair comparison."""
from original import *
rows=[]
for l in ('en','es','news','flores'):
    dat=np.load(OUT/(l+'_numeric.npz'))
    s=dat['es_linked_0']/dat['es_n']
    e=dat['en_linked_0']/dat['en_n']
    idx=np.abs(s-e)<=.05
    x=dat['keep_5']&idx
    rows.append(dict(corpus=l,es_covered=s.mean(),en_covered=e.mean(),matched=int(idx.sum()),
       linked=dat['own_0'][idx].mean(),shared=dat['shared_0'][idx].mean(),n_after=int(x.sum()),
       matched_before=dat['shared_0'][x].mean(),matched_after=dat['shared_5'][x].mean()))
table('balance.csv',rows)
