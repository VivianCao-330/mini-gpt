"""Acquire new held-out stories at a pinned revision; never evaluate models here."""
import hashlib,json,re,time,unicodedata
from pathlib import Path
from datasets import load_dataset
root=Path(__file__).resolve().parent;dest=root/'corpus_v1';dest.mkdir(exist_ok=True);target=dest/'test_raw.jsonl';partial=dest/'test_raw.partial.jsonl'
if target.exists() or partial.exists():raise FileExistsError('Refusing to overwrite holdout or in-progress data')
revision='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64'
def normalized(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
def fingerprint(text):return hashlib.sha256(normalized(text).encode()).hexdigest()
def shingles(text):
 words=normalized(text).split();return {hashlib.blake2b(' '.join(words[i:i+32]).encode(),digest_size=12).hexdigest() for i in range(0,max(0,len(words)-31),8)}
known=set();known_spans=set()
for name in ('train.jsonl','validation.jsonl'):
 for line in (root/'data'/name).open():
  text=json.loads(line)['text'];known.add(fingerprint(text));known_spans.update(shingles(text))
manifest=dict(status='acquiring',dataset='roneneldan/TinyStories',revision=revision,source_split='validation',skip_source_rows=1000,target_documents=5000,selection='First subsequent nonempty unique stories; no model scores used',checks='NFKC/casefold/whitespace exact fingerprint exclusion and sampled 32-word span exclusion against existing train/validation; not exhaustive paraphrase deduplication',evaluation_status='No model evaluated; reserve for confirmation after protocol freeze',rejected_exact=0,rejected_span=0,accepted=0)
(dest/'holdout_manifest.json').write_text(json.dumps(manifest,indent=2));start=time.perf_counter()
ds=load_dataset('roneneldan/TinyStories',revision=revision,split='validation',streaming=True,cache_dir=str(root/'hf_cache'))
with partial.open('x') as f:
 for index,item in enumerate(ds):
  if index<1000:continue
  text=item['text'].strip()
  if not text:continue
  h=fingerprint(text)
  if h in known:manifest['rejected_exact']+=1;continue
  if shingles(text)&known_spans:manifest['rejected_span']+=1;continue
  f.write(json.dumps(dict(text=text,source_row=index,normalized_sha256=h),ensure_ascii=False)+'\n');known.add(h);known_spans.update(shingles(text));manifest['accepted']+=1
  if manifest['accepted']%250==0:
   f.flush();(dest/'holdout_manifest.json').write_text(json.dumps(manifest,indent=2));print('heldout',manifest['accepted'],flush=True)
  if manifest['accepted']==5000:break
if manifest['accepted']!=5000:raise RuntimeError('Insufficient qualifying stories')
partial.rename(target);manifest.update(status='raw_ready_not_evaluated',raw_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),wall_seconds=time.perf_counter()-start)
(dest/'holdout_manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest),flush=True)
