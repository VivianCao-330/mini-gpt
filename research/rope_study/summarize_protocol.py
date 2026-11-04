"""Read-only live summaries of actual protocol logs; no training or test access."""
import argparse,csv,html,json,math,time
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read_json(path):
 for attempt in range(5):
  try:return json.loads(Path(path).read_text())
  except (json.JSONDecodeError,FileNotFoundError):
   if attempt==4:raise
   time.sleep(.1)

def valid_rows(path):
 if not Path(path).exists():return []
 output=[]
 for line in Path(path).read_text().splitlines():
  try:row=json.loads(line)
  except json.JSONDecodeError:continue # an active final line can be incomplete
  if all(math.isfinite(float(row[k])) for k in ('step','train_main_loss','dev_main_loss')):output.append(row)
 return output

def theoretical_forward_flops(model,B,T):
 d=model['d_model'];F=model['d_ff'];L=model['n_layers'];V=model['vocab_size']
 return L*(8*B*T*d*d+4*B*T*d*F+4*B*T*T*d)+2*B*T*d*V

def late_window(rows,total_steps):
 start=4000 if total_steps==5000 else max(1,total_steps-5000)
 return start,[r['dev_main_loss'] for r in rows if start<=r['step']<=total_steps]

def summarize(execution,output):
 execution=Path(execution);output=Path(output);state=read_json(execution);output.mkdir(parents=True,exist_ok=True);figures=output/'figures';figures.mkdir(exist_ok=True)
 summaries=[];logs={};reused=[];failures=[]
 for run in state['runs']:
  if run.get('reused_from'):
   reused.append(run)
   original=next((r for r in state['runs'] if r.get('output')==run['reused_from']),None)
   if original is None:raise ValueError('Reused run has no recorded source')
   run=dict(original,stage=run['stage'],method=run['method'],is_reused=True)
  folder=Path(run['output']);rows=valid_rows(folder/'loss.jsonl')
  if run['status']=='failed':failures.append(run)
  if not rows:continue
  protocol=read_json(folder/'protocol.json');last=rows[-1];best=min(rows,key=lambda r:r['dev_main_loss']);window_start,tail=late_window(rows,protocol['total_steps'])
  seconds=last['recorded_elapsed_seconds'];F=theoretical_forward_flops(protocol['model'],protocol['batch_size'],protocol['context'])
  summaries.append(dict(stage=run['stage'],method=run['method'],seed=run['seed'],peak_lr=run['lr'],status=run['status'],is_reused=run.get('is_reused',False),selection_score_from_driver=run.get('score'),recorded_step=last['step'],planned_steps=protocol['total_steps'],last_train_minibatch_nll=last['train_main_loss'],last_dev_nll=last['dev_main_loss'],best_recorded_dev_nll=best['dev_main_loss'],best_step=best['step'],late_dev_mean=sum(tail)/len(tail) if tail else None,late_window_start_step=window_start,late_window_points=len(tail),total_parameters=protocol['total_parameters'],trainable_parameters=protocol['trainable_parameters'],frequency_trainable_parameters=protocol['frequency_trainable_parameters'],processed_tokens=last['processed_train_tokens'],supervised_tokens=last['supervised_train_tokens'],recorded_wall_seconds=seconds,processed_tokens_per_recorded_second=last['processed_train_tokens']/seconds if seconds else None,approx_dense_forward_flops_per_step=F,approx_3x_forward_train_flops_so_far=3*F*last['step'],source_run=run['output']))
  logs.setdefault(run['stage'],[]).append((run,rows))
 if summaries:
  with (output/'summary.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
 plot_files=[]
 for stage,stage_logs in logs.items():
  fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained')
  for run,rows in stage_logs:
   label=f"{run['method']} s{run['seed']} peakLR{run['lr']:g} | {run['status']} {rows[-1]['step']}/{run['steps']}";steps=[r['step'] for r in rows]
   for ax,key in zip(axs.flat,('train_main_loss','dev_main_loss','lr','frequency_grad_norm_before_clip')):ax.plot(steps,[r[key] for r in rows],label=label,linewidth=1.2,marker=".",markersize=3)
  for ax,title in zip(axs.flat,('Training minibatch NLL before update','Fixed-development token-weighted NLL','Learning rate used','Frequency parameter gradient norm before clipping')):
   ax.set(title=title,xlabel='Optimizer step');ax.grid(alpha=.2);ax.legend(fontsize=6)
  fig.suptitle(stage+' — actual recorded logs, no smoothing')
  for ext in ('png','svg'):fig.savefig(figures/f'{stage}.{ext}',dpi=170)
  plt.close(fig);plot_files.append(stage)
 metadata=dict(status=state['status'],summaries=summaries,reused_runs=reused,failed_runs=failures,selected_learning_rates=state.get('selected_learning_rates'),definitions=['Training NLL is a sampled batch before update; dev is after update on fixed windows; not a fixed-data generalization gap.','Late-window mean is descriptive and may be partial; inspect status and number of points.','Recorded elapsed uses Python perf_counter: training/dev and earlier saves included, last save excluded. System suspend may be excluded, so this is not complete calendar wall-clock. After resume, invocation_timing covers the latest invocation only; lost unsaved work and downtime are not reconstructed. See runtime_measurement_notes.json and training_recovery_audit.json.','Tokens/sec denominator includes dev and logging, not pure training speed.','Dense matmul forward estimate: L(8BTd²+4BTdF+4BT²d)+2BTdV; train≈3× forward excludes norms/softmax/RoPE/optimizer and is not measured FLOPs.','Frozen frequency tensors are nontrainable Parameters for checkpoint uniformity; report total and trainable counts separately.','No statistical superiority claim from a few seeds or selected best single point.']);(output/'summary.json').write_text(json.dumps(metadata,indent=2))
 s='<meta charset="utf-8"><title>RoPE prospective protocol results</title><style>body{font:17px system-ui;max-width:1250px;margin:40px auto;padding:15px;line-height:1.7}img{width:100%}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}</style><h1>RoPE前瞻协议：实时记录快照</h1><p>执行状态：'+html.escape(state['status'])+'。图表仅来自实际日志，不补造未完成结果。学习率筛选、消融与确认分开展示。</p>'
 if not summaries:s+='<p>目前暂无正式训练日志；尚不能比较任何方法的成绩。</p>'
 for stage in plot_files:s+='<h2>'+html.escape(stage)+'</h2><img src="figures/'+stage+'.png">'
 if summaries:
  s+='<div style="overflow-x:auto"><table><tr><th>阶段/方法/seed/LR</th><th>状态/步数</th><th>最新dev</th><th>最低dev</th><th>末段dev均值/点数</th><th>总/可训练参数</th><th>可训练频率参数</th><th>处理/计分训练token</th><th>记录耗时分钟</th><th>含验证token/s</th></tr>'
  for r in summaries:
   rate=r['processed_tokens_per_recorded_second'];rate_text=f'{rate:,.1f}' if rate is not None else '未记录'
   mean_text=f"{r['late_dev_mean']:.6f} / {r['late_window_points']}" if r['late_dev_mean'] is not None else '尚未进入窗口'
   if r['late_dev_mean'] is not None and r['status']!='completed':mean_text+='（未完成）'
   s+=f"<tr><td>{html.escape(r['stage']+' / '+r['method'])} / {r['seed']} / {r['peak_lr']}</td><td>{r['status']} / {r['recorded_step']}</td><td>{r['last_dev_nll']:.6f}</td><td>{r['best_recorded_dev_nll']:.6f}</td><td>{mean_text}</td><td>{r['total_parameters']:,} / {r['trainable_parameters']:,}</td><td>{r['frequency_trainable_parameters']:,}</td><td>{r['processed_tokens']:,} / {r['supervised_tokens']:,}</td><td>{r['recorded_wall_seconds']/60:.2f}</td><td>{rate_text}</td></tr>"
  s+='</table></div><p>5000步试验的末段窗口为4000–5000步；确认训练取计划终点前5000步至终点（修订后36000步为31000–36000步）。窗口未开始不补算均值，尚未完成时标出实际点数。处理token包含重复；计分token排除跨文档预测目标。含验证token/s不是纯训练吞吐。</p>'
 s+='<h2>计算口径与限制</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in metadata['definitions'])+'</ul><p>本页不读取测试数据，不进行模型选择。失败与复用记录均保留在summary.json。研究目标是否完成需另行逐项审计。</p>';temp=output/'report.partial.html';temp.write_text(s);temp.replace(output/'report.html');print('Summary generated',len(summaries),'runs',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--execution',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();summarize(a.execution,a.output)
