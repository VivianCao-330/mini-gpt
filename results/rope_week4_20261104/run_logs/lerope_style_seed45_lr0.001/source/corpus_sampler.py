"""Deterministic non-overlapping training blocks and packed-document boundaries."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

class PackedCorpus:
 def __init__(self,path,split,context,verify=True):
  self.path=Path(path);self.manifest=json.loads((self.path/'manifest.json').read_text());self.context=context
  if self.manifest['status']!='completed':raise ValueError('Corpus must be complete and frozen before training')
  self.arrays=[];self.ends=[];self.counts=[]
  for info in self.manifest['shards']:
   if info['split']!=split:continue
   if verify:
    for key in ('tokens','documents'):
     if digest(self.path/info[key])!=info[key+'_sha256']:raise ValueError('Corpus checksum mismatch')
   data=np.memmap(self.path/info['tokens'],dtype=np.uint16,mode='r');rows=[json.loads(x) for x in (self.path/info['documents']).read_text().splitlines()];ends=np.array([r['text_end'] for r in rows],dtype=np.int64)
   assert len(data)==info['token_count'] and len(rows)==info['document_count'] and np.all(data[ends]==512)
   self.arrays.append(data);self.ends.append(ends)
  if split=='dev':
   # Development shards can be short; join them without removing document boundaries.
   offsets=np.cumsum([0]+[len(a) for a in self.arrays[:-1]])
   ends=np.concatenate([e+offset for e,offset in zip(self.ends,offsets)]);self.arrays=[np.concatenate(self.arrays)];self.ends=[ends]
  self.counts=[max(0,(len(a)-1)//context) for a in self.arrays];self.cumulative=np.cumsum(self.counts)
  if not len(self.cumulative) or self.cumulative[-1]<1:raise ValueError('No valid context blocks')
  self.block_count=int(self.cumulative[-1]);self.dropped_tokens=sum(len(a)-n*context for a,n in zip(self.arrays,self.counts))
 def block(self,index):
  shard=int(np.searchsorted(self.cumulative,index,side='right'));previous=int(self.cumulative[shard-1]) if shard else 0;start=(index-previous)*self.context
  positions=np.arange(start,start+self.context+1);tokens=np.asarray(self.arrays[shard][start:start+self.context+1],dtype=np.int64);docs=np.searchsorted(self.ends[shard],positions,side='left')
  x=tokens[:-1].copy();y=tokens[1:].copy();y[docs[:-1]!=docs[1:]]=-100
  return x,y,docs[:-1].copy()
 def tensors(self,indices,device):
  records=[self.block(int(i)) for i in indices]
  return tuple(torch.from_numpy(np.stack([r[j] for r in records])).to(device) for j in range(3))

class EpochSampler:
 def __init__(self,corpus,seed):
  self.corpus=corpus;self.generator=torch.Generator().manual_seed(seed);self.order=None;self.position=0;self.epoch=0
 def next(self,batch_size,device):
  indices=[]
  while len(indices)<batch_size:
   if self.order is None or self.position==len(self.order):
    self.order=torch.randperm(self.corpus.block_count,generator=self.generator);self.position=0;self.epoch+=1
   count=min(batch_size-len(indices),len(self.order)-self.position);indices.extend(self.order[self.position:self.position+count].tolist());self.position+=count
  return self.corpus.tensors(indices,device)
 def state_dict(self):return dict(generator=self.generator.get_state(),order=self.order,position=self.position,epoch=self.epoch)
 def load_state_dict(self,state):
  self.generator.set_state(state['generator']);self.order=state['order'];self.position=state['position'];self.epoch=state['epoch']
