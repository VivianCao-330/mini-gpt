"""Pinned, bounded-memory corpus expansion; resumable at immutable shard boundaries."""
import argparse,array,concurrent.futures,hashlib,json,pickle,sqlite3,time,unicodedata
from pathlib import Path
from tokenizer import encode
ROOT=Path(__file__).resolve().parent
MERGES=None
REVISION='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def fp(t):return hashlib.sha256(norm(t).encode()).hexdigest()
def spans(t):
 words=norm(t).split()
 return {hashlib.blake2b(' '.join(words[i:i+32]).encode(),digest_size=12).digest() for i in range(0,max(0,len(words)-31),8)}
def init_worker():
 global MERGES
 with (ROOT/'data/bpe_merges.pkl').open('rb') as f:MERGES=pickle.load(f)
def tokenize(t):return encode(t,MERGES)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--target-tokens',type=int,default=300000000);p.add_argument('--dev-documents',type=int,default=2000);p.add_argument('--local-smoke',action='store_true');a=p.parse_args()
 dst=ROOT/('corpus_build_smoke' if a.local_smoke else 'corpus_v1/expanded');dst.mkdir(parents=True,exist_ok=True)
 db=sqlite3.connect(dst/'progress.sqlite');db.execute('CREATE TABLE IF NOT EXISTS seen (hash TEXT PRIMARY KEY)');db.execute('CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY,value TEXT)');db.commit()
 row=db.execute("SELECT value FROM state WHERE key='progress'").fetchone();state=json.loads(row[0]) if row else dict(last_source_row=-1,shards=[],train_tokens=0,dev_tokens=0,train_documents=0,dev_documents=0,rejected_exact=0,rejected_span=0)
 if (dst/'manifest.json').exists() and json.loads((dst/'manifest.json').read_text())['status']=='completed':raise FileExistsError('Completed immutable corpus exists')
 blocked=set();blocked_spans=set()
 paths=[ROOT/'data/train.jsonl',ROOT/'data/validation.jsonl',ROOT/'corpus_v1/test_raw.jsonl']
 for path in paths:
  for line in path.open():
   t=json.loads(line)['text'];blocked.add(fp(t));blocked_spans.update(spans(t))
 source_hashes={str(path):sha(path) for path in paths};begin=time.perf_counter()
 manifest=dict(status='building',dataset='roneneldan/TinyStories',revision=REVISION,source_split='train',target_train_tokens=a.target_tokens,target_dev_documents=a.dev_documents,tokenizer_sha256=sha(ROOT/'data/bpe_merges.pkl'),exclusion_sources_sha256=source_hashes,dev_assignment='sha256(normalized text) first 8 hex digits modulo1000 <5; no model outcomes',deduplication='normalized exact within new corpus, exact and sampled32word span exclusion against old train/val and sealed test; no exhaustive paraphrase or within-new-training span dedup',format='uint16 native little endian, each document followed by EOS512; offsets in shard JSONL',resumable='immutable shard files verified, sqlite last-source-row transaction after commit',**state)
 for info in state['shards']:
  for key in ('tokens','documents'):
   assert sha(dst/info[key])==info[key+'_sha256'],'Existing shard checksum mismatch'
 (dst/'manifest.json').write_text(json.dumps(manifest,indent=2))
 if a.local_smoke:
  stream=({'text':f'Isolated fixture {i} unique words and a short ending.'} for i in range(2000))
 else:
  from datasets import load_dataset
  stream=load_dataset('roneneldan/TinyStories',revision=REVISION,split='train',streaming=True,cache_dir=str(ROOT/'hf_cache'))
 pending=[];pending_hashes=set()
 def flush(pool,last_index):
  nonlocal pending,pending_hashes
  by_split={'train':[],'dev':[]}
  for rec,ids in zip(pending,pool.map(tokenize,(r['text'] for r in pending),chunksize=20)):
   assert ids and min(ids)>=0 and max(ids)<512
   by_split[rec['split']].append((rec,ids))
  index=len(state['shards'])
  for split,items in by_split.items():
   if not items:continue
   stem=f'{index:05d}_{split}';binary=dst/(stem+'.uint16.bin');docfile=dst/(stem+'.jsonl');binary_tmp=dst/(stem+'.tokens.partial');doc_tmp=dst/(stem+'.docs.partial');offset=0
   if binary.exists() or docfile.exists():raise RuntimeError('Uncommitted shard exists; inspect instead of overwrite')
   with binary_tmp.open('wb') as f,doc_tmp.open('w') as g:
    for rec,ids in items:
     f.write(array.array('H',ids+[512]).tobytes());g.write(json.dumps(dict(text=rec['text'],source_row=rec['row'],sha256=rec['hash'],start=offset,text_end=offset+len(ids),end=offset+len(ids)+1),ensure_ascii=False)+'\n');offset+=len(ids)+1
   binary_tmp.rename(binary);doc_tmp.rename(docfile)
   state['shards'].append(dict(split=split,tokens=binary.name,documents=docfile.name,tokens_sha256=sha(binary),documents_sha256=sha(docfile),token_count=offset,document_count=len(items)))
   state[split+'_tokens']+=offset;state[split+'_documents']+=len(items);index+=1
  db.executemany('INSERT INTO seen(hash) VALUES (?)',[(r['hash'],) for r in pending]);state['last_source_row']=last_index;db.execute("INSERT OR REPLACE INTO state VALUES ('progress',?)",(json.dumps(state),));db.commit()
  manifest.update(state,wall_seconds_this_invocation=time.perf_counter()-begin);(dst/'manifest.json').write_text(json.dumps(manifest,indent=2));print('progress',state['train_tokens'],state['dev_documents'],'source',last_index,flush=True);pending=[];pending_hashes=set()
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init_worker) as pool:
  for index,item in enumerate(stream):
   if index<=state['last_source_row']:continue
   t=item['text'].strip()
   if not t:continue
   h=fp(t)
   if h in blocked or h in pending_hashes or db.execute('SELECT 1 FROM seen WHERE hash=?',(h,)).fetchone():state['rejected_exact']+=1;continue
   if not a.local_smoke and spans(t)&blocked_spans:state['rejected_span']+=1;continue
   split='dev' if int(h[:8],16)%1000<5 else 'train'
   if split=='dev' and state['dev_documents']+sum(r['split']=='dev' for r in pending)>=a.dev_documents:continue
   if split=='train' and state['train_tokens']>=a.target_tokens:continue
   pending.append(dict(text=t,row=index,hash=h,split=split));pending_hashes.add(h)
   if len(pending)>=512:flush(pool,index)
   if state['train_tokens']>=a.target_tokens and state['dev_documents']>=a.dev_documents:break
  if pending:flush(pool,index)
 assert state['train_tokens']>=a.target_tokens and state['dev_documents']>=a.dev_documents,'Insufficient data; do not label corpus complete'
 manifest.update(state,status='completed',wall_seconds_this_invocation=time.perf_counter()-begin);(dst/'manifest.json').write_text(json.dumps(manifest,indent=2));print('completed',state['train_tokens'],state['dev_documents'],flush=True)
if __name__=='__main__':main()
