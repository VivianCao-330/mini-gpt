"""Load the original BPE artifact, bound to the frozen training corpus."""
import hashlib,json,pickle
from pathlib import Path
from corpus_sampler import digest
ROOT=Path(__file__).resolve().parent
TOKENIZER_SOURCE_SHA256='cecbc57aaa851e6fbcb3dc4d212eaac1cab91790e5408245cc26cc5dac74fdb5'

def load_locked_tokenizer(protocols,root=ROOT):
 root=Path(root);manifest_path=root/'corpus_v1/expanded/manifest.json'
 data=manifest_path.read_bytes();manifest_sha=hashlib.sha256(data).hexdigest();manifest=json.loads(data)
 if not protocols or any(p['corpus_manifest_sha256']!=manifest_sha for p in protocols):
  raise RuntimeError('Tokenizer corpus identity differs from selected training runs')
 if digest(root/'tokenizer.py')!=TOKENIZER_SOURCE_SHA256:
  raise RuntimeError('Tokenizer implementation changed since evaluation lock')
 artifact=root/'corpus_v1/tokenizer_merges.pkl';raw=artifact.read_bytes();tokenizer_sha=hashlib.sha256(raw).hexdigest()
 if tokenizer_sha!=manifest['tokenizer_sha256']:raise RuntimeError('Original tokenizer artifact changed')
 return pickle.loads(raw),dict(artifact=str(artifact),tokenizer_sha256=tokenizer_sha,tokenizer_source_sha256=TOKENIZER_SOURCE_SHA256,corpus_manifest_sha256=manifest_sha)
