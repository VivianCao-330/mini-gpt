from pathlib import Path
import json,subprocess,sys,time
E=Path(__file__).resolve().parent;H=E.parent/'cuda_handoff_20261103/paired_runtime'
jobs=[('retrieval',[sys.executable,'-u',str(H/'retrieval_probe.py'),'--execution',str(E/'execution_budget_explicit.json'),'--selection',str(E/'sealed_test/checkpoint_selection.json'),'--output',str(E/'retrieval'),'--device','cpu']),('frequency',[sys.executable,'-u',str(E/'confirmation_frequency_recovery.py')])]
try:
 for name,cmd in jobs:
  (E/'recovery_state.json').write_text(json.dumps(dict(status='running',stage=name,command=cmd,epoch=time.time()),indent=2))
  with (E/(name+'_recovery.log')).open('x') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
 (E/'recovery_state.json').write_text(json.dumps(dict(status='completed_analysis_report_pending',epoch=time.time())))
except Exception as e:
 (E/'recovery_state.json').write_text(json.dumps(dict(status='failed',error=repr(e),epoch=time.time())));raise
