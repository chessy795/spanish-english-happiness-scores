from original import *
import tarfile
NTBASE='https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/'
NT=[NTBASE+f for f in ['DOCUMENT_IDS.tsv','NTREX-128/newstest2019-src.eng.txt','NTREX-128/newstest2019-ref.spa.txt']]
def local():
    lock=json.loads((OUT/'sources.json').read_text())
    for u in [EP]+NT:
        f,sha=fetch(u)
        lock[u]=sha
    save('sources.json',lock)
    stamp=WORK/'selected.sha256'
    if stamp.exists() and stamp.read_text().strip()==lock[EP]:
        return
    with gzip.open(fetch(EP)[0],'rb') as g,tarfile.open(fileobj=g,mode='r|',bufsize=1024**2) as t:
        for f in t:
            if not f.isfile() or not ('EN_to_ES/' in f.name or 'ES_to_EN/' in f.name):
                continue
            path=Path(f.name)
            cat=path.parent.name
            if not path.name.startswith("ep-"): continue
            assert cat in ['en_source','es_target','es_source','en_target'] and path.name.startswith('ep-')
            (WORK/cat).mkdir(exist_ok=True)
            (WORK/cat/path.name).write_bytes(t.extractfile(f).read())
    stamp.write_text(lock[EP])
if __name__=='__main__':
    local()

