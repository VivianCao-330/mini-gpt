"""Retrospective report of the first verified pair; reads no test data."""
import datetime,hashlib,html,json,math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research')

def main():
 names=['fixed_seed42_lr0.0001','lerope_style_seed42_lr0.0001'];runs=[];histories=[]
 for name in names:
  folder=ROOT/'experiments/protocol_v1_safe/primary_lr_screen'/name
  protocol=json.loads((folder/'protocol.json').read_text());status=json.loads((folder/'status.json').read_text())
  assert status['status']=='completed' and status['step']==5000
  verification=json.loads((OUT/'completed_run_verification'/f'{name}.json').read_text());assert verification['status']=='verified'
  rows=[json.loads(x) for x in (folder/'loss.jsonl').read_text().splitlines()];histories.append(rows)
  init=json.loads((folder/'initialization.json').read_text())
  runs.append(dict(run=name,protocol=protocol,final_dev_nll=rows[-1]['dev_main_loss'],best_dev_nll=min(r['dev_main_loss'] for r in rows),late_dev_mean=verification['pilot_selection_mean'],recorded_perf_counter_seconds=rows[-1]['recorded_elapsed_seconds'],initial_common_parameter_sha256=init['common_parameter_sha256'],verification_file=f'completed_run_verification/{name}.json'))
 assert runs[0]['initial_common_parameter_sha256']==runs[1]['initial_common_parameter_sha256']
 for key in ('model','seed','total_steps','warmup','peak_lr','context','batch_size','eval_interval','development_sampling_seed','corpus_manifest_sha256','sources','optimizer','sampler'):
  assert runs[0]['protocol'][key]==runs[1]['protocol'][key],key
 assert [r['step'] for r in histories[0]]==[r['step'] for r in histories[1]]
 learn=ROOT/'experiments/protocol_v1_safe/primary_lr_screen'/names[1]
 initial=json.loads((learn/'initialization.json').read_text())['frequencies'];final=json.loads((learn/'diagnostics.jsonl').read_text().splitlines()[-1])['effective_frequencies']
 assert initial.keys()==final.keys()
 # Global sharing exposes the same vector through each layer: count it once.
 initial_vector=next(iter(initial.values()));final_vector=next(iter(final.values()))
 assert all(v==initial_vector for v in initial.values()) and all(v==final_vector for v in final.values())
 assert all(math.isfinite(x) for x in final_vector)
 frequency=[dict(index=i,initial=a,final=b,change=b-a,relative_change=(b-a)/a) for i,(a,b) in enumerate(zip(initial_vector,final_vector))]
 delta={k:runs[1][k]-runs[0][k] for k in ('final_dev_nll','best_dev_nll','late_dev_mean')}
 report=dict(status='Completed first LR pilot pair only; other LR trials, random recipe, confirmation and sealed evaluations pending',captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),retrospective=True,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),runs=runs,learnable_minus_fixed=delta,unique_learnable_frequency_count=len(frequency),frequencies=frequency,negative_frequency_count=sum(x<0 for x in final_vector),sealed_test_accessed=False,interpretation='Small development-only difference at one LR and one seed; not statistical superiority, text quality, or evidence for the random-initialization recipe. Coordinate changes are not function-invariant.')
 (OUT/'first_pair_lr1e4.json').write_text(json.dumps(report,indent=2))
 fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
 for name,rows in zip(('Fixed','Standard-init global log learnable'),histories):
  steps=[r['step'] for r in rows]
  axs[0,0].plot(steps,[r['train_main_loss'] for r in rows],label=name,marker='.',markersize=3)
  axs[0,1].plot(steps,[r['dev_main_loss'] for r in rows],label=name,marker='.',markersize=3)
  tail=[r for r in rows if r['step']>=4000];axs[1,0].plot([r['step'] for r in tail],[r['dev_main_loss'] for r in tail],label=name,marker='.')
 axs[1,1].plot([r['step'] for r in histories[0]],[b['dev_main_loss']-a['dev_main_loss'] for a,b in zip(*histories)],marker='.',markersize=3);axs[1,1].axhline(0,color='black',linewidth=.8)
 for ax,title in zip(axs.flat,('Training minibatch NLL before update','Fixed-development NLL after update','Development NLL: prescribed late window','Development NLL: learnable minus fixed')):
  ax.set(title=title,xlabel='Optimizer step');ax.grid(alpha=.25)
 for ax in (axs[0,0],axs[0,1],axs[1,0]):ax.legend(fontsize=8)
 fig.suptitle('Seed42, peak LR1e-4, 5000 steps — actual logs, no smoothing')
 for ext in ('png','svg'):fig.savefig(OUT/f'first_pair_lr1e4.{ext}',dpi=170)
 plt.close(fig)
 page='<meta charset="utf-8"><title>首组固定与可学习RoPE配对结果</title><style>body{font:17px system-ui;max-width:1100px;margin:35px auto;padding:15px;line-height:1.7}table{border-collapse:collapse}th,td{padding:8px;border:1px solid #ccc}img{width:100%}</style><h1>首组配对结果：seed42，峰值学习率0.0001，5000步</h1><p>本页是完成后回溯整理的开发集学习率筛选报告，不是最终研究结论。共有初始权重哈希一致；有效初始频率一致。两组均使用同一模型、数据、采样和AdamW＋warmup/cosine方案。</p><table><tr><th>条件</th><th>最终/最低dev NLL</th><th>后期五点均值</th><th>可训练参数</th><th>记录计时分钟</th></tr>'
 for label,r in zip(('固定频率','标准初始化、全层共享、log可学习频率'),runs):
  page+=f"<tr><td>{label}</td><td>{r['final_dev_nll']:.8f}</td><td>{r['late_dev_mean']:.8f}</td><td>{r['protocol']['trainable_parameters']:,}</td><td>{r['recorded_perf_counter_seconds']/60:.2f}</td></tr>"
 page+=f"</table><p>可学习减固定：最终NLL {delta['final_dev_nll']:+.8f}，后期五点均值 {delta['late_dev_mean']:+.8f}。差异很小；单seed、单LR开发集结果不能证明统计优势，也不能据此评价生成质量或随机初始化方案。后期窗口为4000/4250/4500/4750/5000步。</p><img src='first_pair_lr1e4.png'><p>训练曲线是更新前当次minibatch；验证曲线是更新后固定20batch、81706个计分token。二者不是固定数据上的泛化gap。每组处理20,480,000个训练token，包含处理次数，不能当作独立样本数。</p>"
 page+='<h2>核验与计时范围</h2><p>final与dev-best均已严格加载并在CPU重算固定验证窗口，全部保存checkpoint的SHA256已记录。计时来自perf_counter，含验证和此前保存，但最后一次保存不在最后CSV/JSONL时间内；系统睡眠可能被排除，不能当作完整日历wall-clock。可学习组曾恢复并经历合盖睡眠，恢复后的invocation_timing只覆盖最新调用；这些耗时也受其他硬件负载影响，不是隔离速度基准。</p><ul>'
 for r in runs:page+=f"<li><a href='{r['verification_file']}'>{html.escape(r['run'])} 核验JSON</a></li>"
 page+='</ul><h2>共享频率的初末值</h2><p>全层共享32个可训练频率参数，按唯一向量计数；log参数化保证频率为正。下面的坐标变化不等于模型功能变化或质量改进。</p><table><tr><th>维度</th><th>初始频率</th><th>最终频率</th><th>相对变化</th></tr>'
 for f in frequency:page+=f"<tr><td>{f['index']}</td><td>{f['initial']:.8g}</td><td>{f['final']:.8g}</td><td>{f['relative_change']:+.3%}</td></tr>"
 page+="</table><p><a href='first_pair_lr1e4.json'>完整JSON</a> · <a href='first_pair_lr1e4.svg'>矢量图</a> · <a href='protocol_live/report.html'>整体实时进度</a> · <a href='runtime_measurement_notes.json'>计时限制</a></p>"
 (OUT/'first_pair_lr1e4.html').write_text(page);print(json.dumps(delta));print('Wrote first_pair_lr1e4.html/json/png/svg')

if __name__=='__main__':main()
