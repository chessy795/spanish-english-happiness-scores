from inputs import *
from collections import defaultdict, Counter
import unicodedata, pickle
tok=re.compile(r"[^\W_\d]+(?:'[^\W_\d]+)*")
def norm(x):
    return unicodedata.normalize('NFC',x.lower().replace("’","'"))
pairs=chart()
choice=Counter(norm(p[1]) for p in pairs)
unique=[p for p in pairs if choice[norm(p[1])]==1]
lex=[{norm(r[0]):float(r[2]) for r in readlex(url)} for url in LEX[::-1]]
links=[{norm(p[j]):p[j+2] for p in unique} for j in [0,1]]
shared=[{norm(p[j]):(p[2]+p[3])/2 for p in unique} for j in [0,1]]
neg=[set('no sin nunca tampoco jamás ni nada nadie ningún ninguna ninguno'.split()),set("no not never neither nor nobody nothing without cannot".split())]
def words(s):
    return tok.findall(norm(s))
def tagged(f,lang,counts):
    result={}
    if not f.exists():
        return result
    blocks=re.split(r'(?m)^<SPEAKER\b',f.read_text(encoding='utf8'))[1:]
    counts['blocks']+=len(blocks)
    for b in blocks:
        tag,sep,body=b.partition('>')
        key=re.search(r'\bID="?([^ "\t]+)',tag)
        if not key or 'LANGUAGE="'+lang.upper()+'"' not in tag:
            counts['tag_skipped']+=1
            continue
        k=key[1]
        if k in result:
            counts['duplicate']+=1
            result[k]=None
        else:
            result[k]=words(re.sub(r'<[^>]+>',' ',body))
    return result
def reads(collection,c):
    if collection=='news':
        d=defaultdict(lambda:[[],[]])
        rows=[fetch(u)[0].read_text(encoding='utf-8-sig').splitlines() for u in NT]
        for k,en,es in zip(*rows,strict=True):
            d[k][0]+=words(es)
            d[k][1]+=words(en)
        yield from d.items()
        return
    lang=collection
    esdir=WORK/('es_source' if lang=='es' else 'es_target')
    endir=WORK/('en_target' if lang=='es' else 'en_source')
    files=sorted(set(f.name for p in (esdir,endir) for f in p.glob('ep-*')))
    c['files']=len(files)
    for f in files:
        a,b=tagged(esdir/f,lang,c),tagged(endir/f,lang,c)
        c['unmatched']+=len(a.keys()^b.keys())
        for k in sorted(a.keys() & b.keys()):
            if a[k] is not None and b[k] is not None:
                yield f[3:11],(a[k],b[k])
def score(w,j):
    lookup=lex[j]
    vals=[lookup[t] for t in w if t in lookup]
    if len(vals)<20:
        return
    mask=neg[j]
    skip=-1
    clean=[]
    for i,t in enumerate(w):
        if t in mask or (j and t.endswith("n't")):
            skip=i+3
        elif i>skip and t in lookup:
            clean.append(lookup[t])
    content=[v for v in vals if abs(v-5)>1]
    link,common=links[j],shared[j]
    anchor=[link[t] for t in w if t in link]
    joint=[common[t] for t in w if t in common]
    def avg(v):
        return sum(v)/len(v) if len(v)>=5 else np.nan
    return (len(w),len(vals),sum(vals)/len(vals),avg(clean),avg(content),avg(anchor),avg(joint),len(joint))
def collect(lang):
    c=Counter()
    rows=[]
    freq=[Counter(),Counter()]
    for k,(a,b) in reads(lang,c):
        c['paired']+=1
        if len(b)==0 or not .5<=len(a)/len(b)<=2:
            c['length']+=1
            continue
        av,bv=score(a,0),score(b,1)
        if not av or not bv:
            c['short']+=1
            continue
        for j,w in enumerate([a,b]):
            freq[j].update(t for t in w if t in lex[j])
        rows.append((k,av,bv))
    c['used']=len(rows)
    print(lang,c,flush=True)
    with (WORK/(lang+'.pickle')).open('wb') as f:
        pickle.dump((c,rows,freq),f)
if __name__=='__main__':
    local()
    for dataset in ['news','en','es']:
        collect(dataset)
