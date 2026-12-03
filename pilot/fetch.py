"""Download public data and model weights, pinned by Git revision. Never load remote code."""
from pathlib import Path
import concurrent.futures as cf, json,hashlib,subprocess,sys
here=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else here/'models'
sources=json.loads((here/'assets.json').read_text())
def fetch(job):
 k,f,size,digest,url=job
 assert f in {'test.tsv','model.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','merges.txt','vocab.json','model.safetensors.index.json'}
 folder=out/k
 folder.mkdir(exist_ok=True,parents=True)
 dest=folder/f
 part=dest.with_suffix(dest.suffix+'.part')
 if not dest.exists():
  subprocess.run(['curl','-fsSL','--proto','=https','--retry','2','--max-time','300',url,'-o',str(part)],check=True)
 else: part=dest
 assert part.stat().st_size==size
 h=hashlib.sha256() if len(digest)==64 else hashlib.sha1(b'blob '+str(size).encode()+b'\0')
 with part.open('rb') as obj:
  for chunk in iter(lambda:obj.read(2**20),b''):h.update(chunk)
 if h.hexdigest()!=digest:raise ValueError(f'Bad hash: {f}')
 if dest!=part:part.rename(dest)
 print('verified',k,f,size,flush=True)
jobs=[]
for k in ('pop','qwen','smol'):
 m=sources[k]
 url='https://huggingface.co/'+('datasets/' if k=='pop' else '')+m['repo']+'/resolve/'+m['sha']+'/'
 for f,(size,digest) in m['files'].items():
  jobs.append((k,f,size,digest,url+f))
with cf.ThreadPoolExecutor(4) as ex:
 for item in ex.map(fetch,jobs): pass
