from pathlib import Path
import json,csv,shutil
O=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');E=O/'confirmation_evaluation_20261104';D=E/'integrated_analysis'
short=list(csv.DictReader((D/'short_experiments.csv').open()));sources={}
for r in short:
 if r['is_reused']=='True':continue
 p=Path(r['source_run'])
 if 'remote_metadata/results' in str(p):p=O/'cuda_handoff_20261103/paired_remote_backup/results'/p.name
 sources[p.name]=(p,r['stage'])
for r in json.loads((E/'execution.json').read_text())['runs']:sources[r['id']]=(Path(r['output']),'primary_confirmation')
assert len(sources)==26
rows=[]
for name,(p,stage) in sources.items():
 protocol=json.loads((p/'protocol.json').read_text());last=json.loads((p/'loss.jsonl').read_text().splitlines()[-1]);timing=json.loads((p/'invocation_timing.json').read_text());assert last['step']==protocol['total_steps']
 rows.append(dict(id=name,stage=stage,device=protocol['environment']['device'],steps=last['step'],total_parameters=protocol['total_parameters'],trainable_parameters=protocol['trainable_parameters'],frequency_trainable_parameters=protocol['frequency_trainable_parameters'],processed_tokens=last['processed_train_tokens'],supervised_tokens=last['supervised_train_tokens'],recorded_seconds=last['recorded_elapsed_seconds'],invocation_seconds=timing['wall_seconds'],tokens_per_recorded_second=last['processed_train_tokens']/last['recorded_elapsed_seconds'],source=str(p)))
with (D/'all_26_run_costs.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
q=json.loads((O/'autodl_handoff_20261104/remote_backup/autodl_queue_state.json').read_text());intervals=sorted((j['started_epoch'],j['ended_epoch']) for j in q['jobs']);merged=[]
for a,b in intervals:
 if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
 else:merged.append([a,b])
result=dict(status='audited_available_records',runs=rows,total_processed_tokens=sum(r['processed_tokens'] for r in rows),total_supervised_tokens=sum(r['supervised_tokens'] for r in rows),sum_invocation_seconds_by_backend={d:sum(r['invocation_seconds'] for r in rows if r['device']==d) for d in sorted({r['device'] for r in rows})},autodl_seven_job_process_interval_union_seconds=sum(b-a for a,b in merged),autodl_seven_job_summed_process_seconds=sum(b-a for a,b in intervals),autodl_interval_source=str(O/'autodl_handoff_20261104/remote_backup/autodl_queue_state.json'),old_gpu_interval_union_seconds=None,actual_rental_cost=None,limitations=['Summed invocation durations double-count concurrent GPU jobs and are not GPU rental hours','AutoDL interval union measures process occupancy including startup/exit and queue polling lag, not kernel activity or billed duration','Old GPU two processes hung during exit, no reliable end timestamps; do not manufacture complete host occupancy','Invoice/rate/instance shutoff times absent, actual monetary cost not derivable','Recorded elapsed uses perf_counter; do not claim calendar wall time including system sleep','Latest invocation timing can exclude work before resume','Mixed backend/hardware/concurrent workload means timing is not isolated method speed evidence'])
(D/'cost_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
for script in ['rope_integrate_results.py','rope_delivery_prepare.py','rope_cost_audit.py']:
 p=Path('/tmp')/script
 if p.exists():shutil.copy2(p,E/script)
print({k:v for k,v in result.items() if k not in ['runs','limitations','autodl_interval_source']})
