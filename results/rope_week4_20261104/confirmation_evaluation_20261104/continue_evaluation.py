from pathlib import Path
import json,time,os,subprocess,sys
E=Path(__file__).resolve().parent
O=E.parent
H=O/'cuda_handoff_20261103/paired_runtime'
R=Path('/Users/caovivian/Documents/Codex/2026-10-26/referenced-chatgpt-conversation-this-is-an/outputs/mini-gpt/research/rope_study')
state=E/'followup_state.json'
def record(**kw):
 state.write_text(json.dumps(dict(epoch=time.time(),**kw),indent=2))
try:
 record(status='waiting_for_sealed_test')
 while True:
  p=E/'sealed_test/test_results.json'
  try:done=p.exists() and json.loads(p.read_text()).get('status')=='completed'
  except json.JSONDecodeError:done=False
  if done:break
  os.kill(12234,0)
  time.sleep(60)
 for name,filename,extra in [('generation','generation_evaluation.py',[]),('length','confirmation_length.py',['--holdout',str(R/'corpus_v1')]),('retrieval','retrieval_probe.py',[])]:
  if (E/name).exists():raise RuntimeError('Refusing existing output '+name)
  command=[sys.executable,'-u',str(H/filename),'--execution',str(E/'execution.json'),'--selection',str(E/'sealed_test/checkpoint_selection.json'),'--output',str(E/name),'--device','cpu']+extra
  record(status='running',stage=name,command=command)
  with (E/(name+'.log')).open('x') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=H)
 record(status='evaluations_completed_frequency_and_report_pending')
except Exception as error:
 record(status='failed',error=repr(error));raise
