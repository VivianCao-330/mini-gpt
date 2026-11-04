"""Tokenize frozen holdout with existing tokenizer; do not evaluate any model."""
from pathlib import Path
import array,concurrent.futures,hashlib,json,pickle,time
import numpy as np
from tokenizer import encode
root=Path(__file__).resolve().parent
merges=None

def init_worker():
 global merges
 with (root/'data/bpe_merges.pkl').open('rb') as f:merges=pickle.load(f)

def tokenize(text):return encode(text,merges)

def main():
 dst=root/'corpus_v1';raw=dst/'test_raw.jsonl';meta=json.loads((dst/'holdout_manifest.json').read_text());assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta['raw_sha256']
 final=dst/'test_tokens.uint16.bin';temp=dst/'test_tokens.partial.bin'
 if final.exists() or temp.exists():raise FileExistsError('Refusing to overwrite heldout tokens')
 records=[json.loads(x) for x in raw.read_text().splitlines()];offsets=[];count=0;start=time.perf_counter()
 with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init_worker) as pool,temp.open('xb') as f:
  for i,ids in enumerate(pool.map(tokenize,(r['text'] for r in records),chunksize=20)):
   assert ids and min(ids)>=0 and max(ids)<512
   offsets.append(dict(document=i,start=count,text_end=count+len(ids),end_with_eos=count+len(ids)+1,source_row=records[i]['source_row']))
   values=array.array('H',ids+[512]);assert values.itemsize==2;f.write(values.tobytes());count+=len(values)
   if (i+1)%500==0:print('tokenized',i+1,flush=True)
 temp.rename(final);(dst/'test_document_offsets.json').write_text(json.dumps(offsets))
 data=np.memmap(final,dtype=np.uint16,mode='r');assert len(data)==count
 for off in offsets:assert int(data[off['text_end']])==512
 # Roundtrip only; no generation, likelihood or model selection performed.
 with (root/'data/bpe_merges.pkl').open('rb') as f:local=pickle.load(f)
 from tokenizer import build_vocab
 vocab=build_vocab(local)
 for i in (0,len(offsets)//2,len(offsets)-1):
  off=offsets[i];decoded=b''.join(vocab[int(t)] for t in data[off['start']:off['text_end']]).decode('utf-8');assert decoded==records[i]['text']
 meta.update(status='tokenized_frozen_not_evaluated',tokens=count,dtype='uint16',byteorder='little' if array.array('H',[1]).tobytes()[0]==1 else 'big',tokenizer_sha256=hashlib.sha256((root/'data/bpe_merges.pkl').read_bytes()).hexdigest(),tokens_sha256=hashlib.sha256(final.read_bytes()).hexdigest(),offsets_sha256=hashlib.sha256((dst/'test_document_offsets.json').read_bytes()).hexdigest(),tokenization_wall_seconds=time.perf_counter()-start,roundtrip_samples_verified=3,eos_boundaries_verified=len(offsets))
 (dst/'holdout_manifest.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
