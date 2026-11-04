"""Rebuild summaries and plots from recorded logs; never retrain or overwrite logs."""
import argparse,csv,html,json,math,platform,hashlib
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import GPT
from experiments import batch,loss,digest
FIELDS=('vocab_size','d_model','n_heads','d_ff','n_layers','use_rope','activation','ffn_bias','tied_embedding','qk_norm','use_ffn_norm','sliding_window','n_kv_heads','mtp_block_num','mtp_weight','attention_bias','head_bias','learnable_rope','norm_type','norm_bias','rope_shared_log')

def summarize(suite):
 suite=Path(suite);torch.set_num_threads(4);figdir=suite/'figures';figdir.mkdir(exist_ok=True)
 summaries=[];logs={};checks=[];manifests=[]
 for folder in sorted(suite.glob('*_seed*')):
  if not (folder/'manifest.json').exists():continue
  m=json.loads((folder/'manifest.json').read_text());manifests.append(m)
  if m['status']!='completed':continue
  c=m['config'];rows=list(csv.DictReader((folder/'loss.csv').open()));last=rows[-1];best=min(rows,key=lambda r:float(r['val_main_loss']))
  assert digest(folder/'checkpoint.pt')==m['checkpoint_sha256']
  ck=torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True);assert ck['step']==c['max_steps'] and ck['config']==c
  model=GPT(**{k:c[k] for k in FIELDS if k in c});model.load_state_dict(ck['model'],strict=True);model.eval()
  val=Path(__file__).parent/'data/validation_tokens.pt';assert digest(val)==m['data_sha256'][val.name]
  ids=torch.load(val,weights_only=True);rng=torch.Generator().manual_seed(m['validation_seed'])
  with torch.no_grad():checked=sum(loss(model,*batch(ids,c,rng,'cpu')).item() for _ in range(c['eval_batches']))/c['eval_batches']
  assert abs(checked-float(last['val_main_loss']))<1e-4
  name=folder.name;logs[name]=rows
  summaries.append(dict(condition=name,status='completed',device=m['device'],steps=int(last['step']),parameters=m['parameters'],final_train_minibatch_main=float(last['train_main_loss']),final_train_minibatch_total=float(last['train_total_loss']),final_train_minibatch_mtp=float(last['train_mtp_loss']),final_val=float(last['val_main_loss']),best_recorded_val=float(best['val_main_loss']),best_step=int(best['step']),val_perplexity=math.exp(float(last['val_main_loss'])),elapsed_seconds=float(last['elapsed_seconds']),cpu_verified_val=checked))
  checks.append(dict(condition=name,checkpoint_sha256=True,strict_load=True,validation_data_sha256=True,cpu_validation_difference=checked-float(last['val_main_loss'])))
 if not summaries:return
 with (suite/'summary.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
 (suite/'verification.json').write_text(json.dumps(dict(runs=checks,tolerance=1e-4),indent=2))
 sources={str(p.relative_to(suite/'source')):digest(p) for p in (suite/'source').rglob('*') if p.is_file()} if (suite/'source').exists() else {}
 (suite/'protocol.json').write_text(json.dumps(dict(record_type='Retrospective compilation of original manifests and logs; not a launch-time record',status='completed' if all(m['status']=='completed' for m in manifests) else 'partial',configs=[m['config'] for m in manifests],data_sha256=manifests[0]['data_sha256'],archived_source_sha256=sources,limitations=['Training losses are sampled minibatch values BEFORE update; validation AFTER update on fixed sampled windows.','No historical fixed train-evaluation loss was recorded; none has been invented.','MTP total losses have different objectives and must not be ranked against each other.','Single seed per suite; MPS not strictly deterministic.'],),indent=2))
 (suite/'environment.json').write_text(json.dumps(dict(record_type='Report-generation environment; training versions remain in each manifest',python=platform.python_version(),torch=torch.__version__,platform=platform.platform()),indent=2))
 fig,axs=plt.subplots(2,2,figsize=(14,9))
 for name,rows in logs.items():
  steps=[int(r['step']) for r in rows]
  for ax,key in zip(axs.flat,('val_main_loss','train_main_loss','train_total_loss','train_mtp_loss')):ax.plot(steps,[float(r[key]) for r in rows],label=name,linewidth=1.4)
 for ax,title in zip(axs.flat,('Validation main loss (comparable)','Training main loss (sampled minibatch)','Training total loss (different MTP objectives)','Training auxiliary MTP loss')):
  ax.set(title=title,xlabel='Optimizer step',ylabel='Cross-entropy');ax.grid(alpha=.25);ax.legend(fontsize=6)
 fig.tight_layout()
 for ext in ('png','svg'):fig.savefig(figdir/f'loss.{ext}',dpi=160)
 plt.close(fig)
 s='<meta charset="utf-8"><title>Experiment report</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}img{width:100%}td,th{padding:8px;border:1px solid #ccc}pre{white-space:pre-wrap}</style><h1>'+html.escape(suite.name)+'</h1><p>由原始CSV、manifest和checkpoint回溯整理。训练曲线为更新前的采样minibatch loss；验证是更新后的固定窗口main loss。没有补造历史train-eval数据。MTP total loss不可跨目标直接排名。</p><img src="figures/loss.png"><table><tr><th>条件</th><th>最终验证</th><th>最低验证</th><th>步数</th><th>参数</th></tr>'
 for r in summaries:s+=f"<tr><td>{r['condition']}</td><td>{r['final_val']:.6f}</td><td>{r['best_recorded_val']:.6f}</td><td>{r['steps']}</td><td>{r['parameters']}</td></tr>"
 s+='</table><p>核验：checkpoint SHA256、严格加载、验证数据SHA256、CPU重新计算验证loss均通过。Bias实验线性bias使用默认随机初始化；RoPE旧短实验频率参与weight decay，长实验排除频率weight decay，需区分。</p>'
 for name in logs:
  p=suite/name/'samples.json'
  if p.exists():
   s+='<h2>'+html.escape(name)+'</h2>'
   for r in json.loads(p.read_text()):s+='<pre>'+html.escape(r['text'])+'</pre>'
 (suite/'report.html').write_text(s)
 print(suite,'verified',len(summaries),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('suites',nargs='+');a=p.parse_args()
 for s in a.suites:summarize(s)
