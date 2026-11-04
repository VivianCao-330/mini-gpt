"""Read-only verification of a committed shard snapshot during acquisition."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from prepare_training_corpus import fp,sha
ROOT=Path(__file__).resolve().parent

def main():
 corpus=ROOT/'corpus_v1/expanded'
 for _ in range(10):
  try:raw=(corpus/'manifest.json').read_bytes();manifest=json.loads(raw);break
  except json.JSONDecodeError:time.sleep(.2)
 else:raise RuntimeError('Could not read consistent manifest snapshot')
 started=time.perf_counter();blocked=set()
 for p in (ROOT/'data/train.jsonl',ROOT/'data/validation.jsonl',ROOT/'corpus_v1/test_raw.jsonl'):
  for line in p.open():blocked.add(fp(json.loads(line)['text']))
 seen=set();source_rows=set();counts={'train':0,'dev':0};tokens={'train':0,'dev':0};last={'train':-1,'dev':-1}
 for i,shard in enumerate(manifest['shards']):
  for key in ('tokens','documents'):assert sha(corpus/shard[key])==shard[key+'_sha256']
  data=np.memmap(corpus/shard['tokens'],dtype=np.uint16,mode='r');rows=[json.loads(x) for x in (corpus/shard['documents']).read_text().splitlines()];assert len(data)==shard['token_count'];assert len(rows)==shard['document_count'];end=0;split=shard['split']
  for rec in rows:
   assert rec['start']==end and rec['text_end']>=rec['start'] and rec['end']==rec['text_end']+1
   assert int(data[rec['text_end']])==512
   assert fp(rec['text'])==rec['sha256'] and rec['sha256'] not in blocked and rec['sha256'] not in seen
   assert rec['source_row'] not in source_rows and rec['source_row']>last[split]
   expected_dev=int(rec['sha256'][:8],16)%1000<5;assert expected_dev==(split=='dev')
   seen.add(rec['sha256']);source_rows.add(rec['source_row']);last[split]=rec['source_row'];counts[split]+=1;end=rec['end']
  assert end==len(data) and int(data.max())<=512;tokens[split]+=len(data)
  if (i+1)%250==0:print('verified shards',i+1,flush=True)
 for split in ('train','dev'):
  assert counts[split]==manifest[split+'_documents'];assert tokens[split]==manifest[split+'_tokens']
 out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');record=dict(status='verified_committed_snapshot',corpus_status_at_snapshot=manifest['status'],manifest_snapshot_sha256=hashlib.sha256(raw).hexdigest(),shards_verified=len(manifest['shards']),documents_verified=counts,tokens_verified=tokens,checks=['All shard SHA256s match','All offsets contiguous, complete, EOS correct and IDs<=512','Every text normalized fingerprint matches','No normalized exact duplicates within/across new train/dev','No exact overlap with old train/val or frozen test','Deterministic dev hash assignment and unique/increasing source rows'],limitations=['Snapshot may precede acquisition completion','Sampled32word span exclusion performed by builder, not recomputed here','No exhaustive paraphrase deduplication'],wall_seconds=time.perf_counter()-started)
 (out/'corpus_snapshot_verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
if __name__=='__main__':main()
