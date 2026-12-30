import json, pathlib, hashlib, concurrent.futures, urllib.request, time
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=pathlib.Path,required=True)
ROOT=parser.parse_args().root
ROOT.mkdir(parents=True,exist_ok=True)
manifest=json.loads(pathlib.Path(__file__).with_name('source_manifest.json').read_text())
(ROOT/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
def download(f):
    if f['type']!='file': return
    p=ROOT/'raw'/f['path']; p.parent.mkdir(parents=True,exist_ok=True)
    def valid(q):
        if not q.exists() or q.stat().st_size!=f['size']: return False
        if 'lfs' not in f: return True
        with q.open('rb') as h: return hashlib.file_digest(h,'sha256').hexdigest()==f['lfs']['oid']
    if valid(p): return
    tmp=p.with_suffix(p.suffix+'.mirror.part')
    for attempt in range(20):
        try:
            start=tmp.stat().st_size if tmp.exists() else 0
            if start==f['size'] and valid(tmp): tmp.replace(p); return
            u='https://hf-mirror.com/datasets/allenai/WildChat-1M/resolve/'+manifest['revision']+'/'+f['path']
            req=urllib.request.Request(u,headers={'Range':f'bytes={start}-'})
            with urllib.request.urlopen(req,timeout=45) as r:
                if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                    raise ValueError('Range mismatch')
                with tmp.open('ab') as w:
                    while block:=r.read(256*1024):
                        w.write(block)
                        start+=len(block)
                        if start//(32*1024*1024)!=(start-len(block))//(32*1024*1024):
                            print('PROGRESS',f['path'],start,f['size'],flush=True)
            if not valid(tmp): raise ValueError('Size or SHA256 mismatch')
            tmp.replace(p); print('VERIFIED',f['path'],flush=True); return
        except Exception as e:
            print('Retry',attempt+1,f['path'],repr(e),flush=True)
            if attempt==19: raise
            time.sleep(2)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(download,manifest['files']))
    print('ALL FILES VERIFIED',flush=True)
