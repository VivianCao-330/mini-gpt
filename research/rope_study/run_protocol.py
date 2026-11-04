"""Execute the fixed protocol sequentially; immutable source checks and fail records."""
import argparse,hashlib,json,statistics,subprocess,sys,time,os,fcntl,shutil,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ACTIVE_RECORD=None
PLAN=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research/prospective_training_protocol.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def flags(method):
 result=[]
 for key in ('initialization','sharing','parameterization'):result.extend(['--'+key,str(method[key])])
 if method.get('frozen'):result.append('--frozen')
 if method.get('independent_layer_initialization'):result.append('--independent-layer-initialization')
 return result

def select_lr(entries):
 valid=[e for e in entries if e.get('score') is not None]
 if not valid:return None
 best=min(e['score'] for e in valid)
 return min((e for e in valid if e['score']<=best+1e-4),key=lambda e:e['lr'])

def main():
 global ACTIVE_RECORD
 p=argparse.ArgumentParser();p.add_argument('--corpus',type=Path,default=ROOT/'corpus_v1/expanded');p.add_argument('--output',type=Path,default=ROOT/'experiments/protocol_v1');p.add_argument('--wait-for-corpus',action='store_true');p.add_argument('--dry-run',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--device',choices=['cpu','mps'],default='mps');p.add_argument('--confirmation-steps',type=int,choices=[36000,72000],default=72000);a=p.parse_args();plan=json.loads(PLAN.read_text());plan_sha=sha(PLAN)
 def check_sources():
  if sha(PLAN)!=plan_sha:raise RuntimeError('Prospective plan changed during execution')
  for name,digest in plan['implementation_sha256'].items():
   if sha(ROOT/name)!=digest:raise RuntimeError('Frozen implementation changed: '+name)
 check_sources()
 if a.dry_run:
  for m in plan['primary_methods']:print(m['id'],flags(m))
  for m in plan['exploratory_factorial']:print(m['id'],flags(m))
  print('Dry-run: source hashes and CLI factors verified; no training started');return
 a.output.mkdir(parents=True,exist_ok=True);record=a.output/'execution.json'
 lock=(a.output/'driver.lock').open('a')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if record.exists() and not a.resume:raise FileExistsError('Existing protocol execution must be audited before resuming; no automatic overlapping workers')
 if a.resume and not record.exists():raise FileNotFoundError(record)
 ACTIVE_RECORD=record
 status=dict(status='waiting_for_corpus',protocol_sha256=plan_sha,driver_pid=__import__('os').getpid(),started_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),runs=[])
 if a.resume:
  previous=json.loads(record.read_text());assert previous['protocol_sha256']==plan_sha
  for pid in [previous.get('driver_pid'),*(e.get('pid') for e in previous['runs'] if e.get('status')=='running')]:
   if pid:
    try:os.kill(pid,0)
    except ProcessLookupError:pass
    else:raise RuntimeError(f'Previous PID {pid} exists; audit before recovery')
  stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
  recovery=a.output/'recovery'/stamp;recovery.mkdir(parents=True,exist_ok=False)
  shutil.copy2(record,recovery/'execution_before_resume.json')
  for e in previous['runs']:
   if e.get('status')=='running':
    folder=Path(e['output']);shutil.copytree(folder,recovery/folder.name)
  status=previous;status['driver_pid']=os.getpid();status.setdefault('recoveries',[]).append(dict(utc=stamp,backup=str(recovery),reason='Previous driver and child PIDs absent; resume saved optimizer/sampler/model state, retaining interrupted artifacts'))
 if any(e.get('stage')=='primary_confirmation' for e in status['runs']) and status.get('confirmation_steps',72000)!=a.confirmation_steps:raise RuntimeError('Cannot change started confirmation budget')
 status['confirmation_steps']=a.confirmation_steps
 def publish():
  tmp=record.with_suffix('.partial');tmp.write_text(json.dumps(status,indent=2));tmp.replace(record)
 publish()
 while True:
  check_sources();manifest=a.corpus/'manifest.json'
  try:
   complete=manifest.exists() and json.loads(manifest.read_text())['status']=='completed'
  except (json.JSONDecodeError,FileNotFoundError):
   # Builder may be between truncate and write. This is not a failed corpus.
   complete=False
  if complete:break
  if not a.wait_for_corpus:raise RuntimeError('Corpus incomplete; pass wait flag or return after data completion')
  time.sleep(20)
 if a.resume:assert status['corpus_manifest_sha256']==sha(manifest),'Corpus changed before recovery'
 status.update(status='running',corpus_manifest_sha256=sha(manifest));publish()
 cache={}
 def run(stage,method,seed,lr,steps):
  check_sources();options=tuple(flags(method));key=(options,seed,lr,steps)
  if key in cache:
   previous=cache[key];status['runs'].append(dict(stage=stage,method=method['id'],reused_from=previous['output'],status=previous['status']));publish();return previous
  folder=a.output/stage/f"{method['id']}_seed{seed}_lr{lr:g}";folder.parent.mkdir(parents=True,exist_ok=True)
  command=[sys.executable,str(ROOT/'train_study.py'),'--corpus',str(a.corpus),'--output',str(folder),'--seed',str(seed),'--lr',str(lr),'--steps',str(steps),'--warmup','1000','--device',a.device,*options]
  existing=[e for e in status['runs'] if e.get('output')==str(folder)]
  if existing:
   assert a.resume and len(existing)==1
   entry=existing[0]
   saved_command=entry['command'];device_index=command.index('--device')+1
   command[device_index]=saved_command[device_index]
   assert saved_command==command
   if entry['status']=='completed':
    saved=json.loads((folder/'status.json').read_text());assert saved['status']=='completed' and saved['step']==steps
    cache[key]=entry;return entry
   if entry['status']!='running':raise RuntimeError('Failed trial requires separate audit: '+str(folder))
   saved=json.loads((folder/'status.json').read_text());assert 0<saved['step']<steps
   assert (folder/'checkpoint_latest.pt').is_file()
   entry.setdefault('interrupted_attempts',[]).append(dict(pid=entry.get('pid'),step=saved['step'],recovery=status['recoveries'][-1]))
   command=command+['--resume'];log=folder.parent/(folder.name+'.resume.'+stamp+'.log');entry['resume_command']=command;entry['resume_log']=str(log)
  else:
   if folder.exists():raise FileExistsError('Refusing to overwrite '+str(folder))
   log=folder.parent/(folder.name+'.log');entry=dict(stage=stage,method=method['id'],seed=seed,lr=lr,steps=steps,output=str(folder),status='running',command=command);status['runs'].append(entry)
  publish()
  with log.open('x') as f:
   process=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);entry['pid']=process.pid;publish();code=process.wait()
  entry.update(status='completed' if code==0 else 'failed',exit_code=code)
  if code==0:
   run_status=json.loads((folder/'status.json').read_text());assert run_status['status']=='completed' and run_status['step']==steps
   rows=[json.loads(x) for x in (folder/'loss.jsonl').read_text().splitlines()];tail=[r['dev_main_loss'] for r in rows if r['step'] in (4000,4250,4500,4750,5000)]
   if steps==5000:
    assert len(tail)==5;entry['score']=statistics.mean(tail)
  publish();cache[key]=entry;return entry
 selected={}
 for method in plan['primary_methods']:
  results=[run('primary_lr_screen',method,42,lr,5000) for lr in (.0001,.0003,.001)]
  winner=select_lr(results)
  if winner is None:raise RuntimeError('No stable LR trial for '+method['id']+'; stop rather than declare another method superior')
  selected[method['id']]=dict(lr=winner['lr'],selection_score=winner['score'],source_run=winner['output'])
 status['selected_learning_rates']=selected;publish();(a.output/'selected_learning_rates.json').write_text(json.dumps(selected,indent=2))
 for method in plan['exploratory_factorial']:run('factorial_mechanism_discovery',method,42,.0003,5000)
 for seed in (43,44,45):
  for method in plan['primary_methods']:
   result=run('primary_confirmation',method,seed,selected[method['id']]['lr'],a.confirmation_steps)
   if result['status']!='completed':raise RuntimeError('Confirmation run failed; requires audit, not silent method change')
 status['status']='training_complete_test_still_sealed';publish();print(status['status'],flush=True)
if __name__=='__main__':
 try:
  main()
 except Exception as error:
  if ACTIVE_RECORD is not None and ACTIVE_RECORD.exists():
   state=json.loads(ACTIVE_RECORD.read_text());state.update(status='driver_failed_requires_audit',error=repr(error));ACTIVE_RECORD.write_text(json.dumps(state,indent=2))
  raise

