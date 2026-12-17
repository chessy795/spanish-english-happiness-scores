"""Relax one condition at a time and check for empty or conflicting source tags."""
from score import *
from robust import linked
from csv import DictWriter
from random import Random
def byfile(f,c):
    if not f.exists():
        return {}
    groups={}
    for b in re.split(r'(?m)^<SPEAKER\b',f.read_text(encoding='utf8'))[1:]:
        tag,sep,body=b.partition('>')
        key=re.search(r'\bID="?([^ "\t]+)',tag)
        if not key:
            c['bad']+=1
            continue
        k=key[1]
        if k in groups:
            c['duplicate']+=1
            groups[k]=None
        else:
            lang=re.search(r'\bLANGUAGE="([^"]*)"',tag)
            person=re.search(r'\bNAME="([^"]*)"',tag)
            groups[k]=(lang[1].lower() if lang else '',norm(person[1]) if person else '',words(re.sub(r'<[^>]+>',' ',body)))
    return groups
def check(l,valid):
    dirs=[WORK/('es_source' if l=='es' else 'es_target'),WORK/('en_source' if l=='en' else 'en_target')]
    rows=[]
    c=Counter()
    keys=[{p[j]:(p[2]+p[3])/2 for p in valid} for j in range(2)]
    for f in sorted(set(f.name for p in dirs for f in p.glob('ep-*'))):
        a,b=(byfile(p/f,c) for p in dirs)
        c['unpaired']+=len(a.keys()^b.keys())
        for k in sorted(a.keys()&b.keys()):
            if not a[k] or not b[k]:
                continue
            tag1,name1,s=a[k]
            tag2,name2,e=b[k]
            if l not in [tag1,tag2] or any(t not in (l,'') for t in (tag1,tag2)):
                c['conflict']+=1
                continue
            strict=tag1==tag2==l
            c['both_tags' if strict else 'one_tag']+=1
            if not e or not .5<=len(s)/len(e)<=2:
                continue
            full=[[lex[j][t] for t in w if t in lex[j]] for j,w in enumerate((s,e))]
            if min(map(len,full))<20:
                continue
            paired=[[keys[j][t] for t in w if t in keys[j]] for j,w in enumerate((s,e))]
            def gap(score):
                return sum(score[0])/len(score[0])-sum(score[1])/len(score[1])
            rows.append((strict,bool(name1 and name1==name2),gap(full),gap(paired) if min(map(len,paired))>=5 else np.nan))
    v=np.array(rows)
    out={}
    for name,idx in [('all',v[:,0]>=0),('strict',v[:,0]>0),('names',(v[:,0]>0)&(v[:,1]>0)),('single',v[:,0]==0)]:
        out[name]={'n':int(sum(idx)),'raw':v[idx,2].mean(),'shared':np.nanmean(v[idx,3]),'n_shared':int(np.isfinite(v[idx,3]).sum())} if idx.any() else {'n':0}
    out['flow']=c
    print(l,out,flush=True)
    return out
if __name__=='__main__':
    words_ok=linked()
    save('direction.json',{l:check(l,words_ok) for l in ['es','en']})
