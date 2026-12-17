"""Check compatibility of S6 Pearson p-values with a two-sided textbook test at candidate row counts."""
from original import *
from scipy.stats import t
from scipy.optimize import brentq
def run():
    # Counts from Table S1 in the order of S6. P values from S6.
    lengths=[7189,6379,6415,7133,7119,5000,5000,6902,7056,5000,6726,6459,6575,6192,6097,6569,6186,9999,7044,6728,5980,5000,5389,10000]
    pvals=[3.38e-22,1.51e-3,1.14e-4,6.33e-13,5.98e-4,3.03e-3,6.93e-5,1.11e-15,9.20e-19,6.56e-12,1.48e-3,1.47e-5,2.38e-5,6.80e-4,8.12e-1,6.08e-5,2.36e-2,7.10e-6,2.14e-5,8.29e-3,2.09e-2,2.53e-7,8.22e-44,1.48e-11]
    def pval(r,n):
        return 2*t.sf(abs(r)*np.sqrt((n-2)/(1-r*r)),n-2)
    def check(n,p,r):
        extra=.5*10**(int(np.floor(np.log10(p)))-2)
        return bool(pval(abs(r)+.0005,n)<=p+extra and pval(abs(r)-.0005,n)>=p-extra)
    rows=[]
    for line,n,p in zip(S6.splitlines(),lengths,pvals,strict=True):
        k,r,*_=line.split()
        r=float(r)
        rows.append(dict(corpus=k,S1_n=n,S6_r=r,S6_p=p,p5000=pval(r,5000),p_s1=pval(r,n),
            compatible5000=check(5000,p,r),compatibleS1=check(n,p,r)))
    table('s6_diagnostic.csv',rows)
    print([sum(x[k] for x in rows) for k in ['compatible5000','compatibleS1']])
if __name__=='__main__':
    run()
