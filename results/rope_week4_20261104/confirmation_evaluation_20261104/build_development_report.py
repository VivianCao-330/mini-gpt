from pathlib import Path
import json,statistics,csv,html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');E=O/'confirmation_evaluation_20261104';out=E/'development_report';out.mkdir(exist_ok=True);(out/'figures').mkdir(exist_ok=True)
s=json.loads((E/'execution.json').read_text());records=[];curves={};names={'fixed':'固定 RoPE','lerope_style':'标准初始化＋全层共享 log 可学习','original_random_layer_direct':'随机初始化＋各层独立 direct 可学习'}
for r in s['runs']:
 p=Path(r['output']);protocol=json.loads((p/'protocol.json').read_text());v=json.loads(Path(r['verification']).read_text());rows=[json.loads(l) for l in (p/'loss.jsonl').read_text().splitlines()];last=rows[-1];best=min(rows,key=lambda x:x['dev_main_loss']);curves[(r['method'],r['seed'])]=rows
 records.append(dict(method=r['method'],seed=r['seed'],final_dev=last['dev_main_loss'],minimum_dev=best['dev_main_loss'],minimum_step=best['step'],late_dev_mean=statistics.mean(x['dev_main_loss'] for x in rows if 31000<=x['step']<=36000),train_last_minibatch=last['train_main_loss'],parameters=protocol['total_parameters'],trainable_parameters=protocol['trainable_parameters'],processed_tokens=last['processed_train_tokens'],invocation_seconds=v['invocation_timing']['wall_seconds'],recorded_seconds=v['recorded_wall_seconds'],recorded_tokens_per_second=last['processed_train_tokens']/v['recorded_wall_seconds'],cpu_final_dev=v['checkpoints'][0]['cpu_nll'],verification=str(r['verification']),path=str(p)))
stats={}
for method in names:
 a=[r['final_dev'] for r in records if r['method']==method];stats[method]={'mean':statistics.mean(a),'sample_sd':statistics.stdev(a)}
deltas=[]
for seed in [43,44,45]:
 d={r['method']:r['final_dev'] for r in records if r['seed']==seed};deltas.append({'seed':seed,'random_minus_fixed':d['original_random_layer_direct']-d['fixed'],'random_minus_shared_log':d['original_random_layer_direct']-d['lerope_style']})
result={'status':'verified_development_results_only_test_and_text_pending','runs':records,'final_dev_statistics':stats,'paired_deltas':deltas,'interpretation':'No consistent random-initialization win across all seeds; recipe differs in initialization, sharing and parameterization; 3seed descriptive only.'};(out/'results.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
with (out/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
colors={'fixed':'#2563eb','lerope_style':'#f59e0b','original_random_layer_direct':'#16a34a'}
fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True)
for col,seed in enumerate([43,44,45]):
 for method in names:
  rows=curves[(method,seed)];steps=[x['step'] for x in rows]
  axs[0,col].plot(steps,[x['train_main_loss'] for x in rows],label=method,color=colors[method],alpha=.8,lw=1)
  axs[1,col].plot(steps,[x['dev_main_loss'] for x in rows],label=method,color=colors[method])
 axs[0,col].set_title(f'Seed {seed}');axs[0,col].set_ylabel('Logged pre-update minibatch train NLL');axs[1,col].set_ylabel('Fixed-window post-update dev NLL');axs[1,col].set_xlabel('Optimizer steps');axs[1,col].set_ylim(.98,1.55)
 for ax in axs[:,col]:ax.grid(alpha=.2)
axs[0,0].legend(fontsize=7);fig.suptitle('RoPE confirmation: training and development losses (dev zoomed)');fig.tight_layout();fig.savefig(out/'figures/loss.png',dpi=160);fig.savefig(out/'figures/loss.svg');plt.close(fig)
def table(headers,rows):return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'
body='<h1>RoPE：九组确认实验的已核验开发集结果</h1><p><strong>阶段报告：测试集、文本、长度和检索评估尚未完成。</strong>全部9组训练36000步，final与dev-best均已独立CPU复核；所有checkpoint已保存于Mac。</p><h2>当前结论</h2><p>随机方案的平均开发集loss略低，但不是三个seed都获胜：seed43和45低于固定RoPE，seed44高于固定RoPE。差距很小，不能据此认定随机初始化稳定有效，更不能认定生成文本更好或超过LeRoPE论文。共享log组只是本项目中的相关设计基线，并非论文完整复现。</p>'
body+=table(['方法','seed43','seed44','seed45','均值 ± 样本SD'],[[names[m]]+[f"{next(r['final_dev'] for r in records if r['method']==m and r['seed']==k):.6f}" for k in [43,44,45]]+[f"{stats[m]['mean']:.6f} ± {stats[m]['sample_sd']:.6f}"] for m in names])
body+='<h2>配对差值（负数代表随机方案更低）</h2>'+table(['seed','随机－固定','随机－共享log'],[[r['seed'],f"{r['random_minus_fixed']:+.6f}",f"{r['random_minus_shared_log']:+.6f}"] for r in deltas])
body+='<h2>训练与开发集曲线</h2><img src="figures/loss.png" style="width:100%"><p>训练线是日志记录的更新前minibatch loss，并非固定训练窗口；开发集是更新后相同固定窗口。开发集纵轴放大，早期高loss超出图示范围；完整数值在原始日志。</p><h2>每组最低loss与成本</h2>'
body+=table(['方法','seed','最终dev','最低dev','最低步数','总/可训练参数','计时小时','处理tokens'],[[names[r['method']],r['seed'],f"{r['final_dev']:.6f}",f"{r['minimum_dev']:.6f}",r['minimum_step'],f"{r['parameters']:,} / {r['trainable_parameters']:,}",f"{r['invocation_seconds']/3600:.3f}",f"{r['processed_tokens']:,}"] for r in records])
body+='<h2>解释边界</h2><p>三seed仅描述性比较。三种主方案同时涉及初始化、共享与direct/log参数化，因此主对比不能单独归因于随机初始化，须结合已有机制消融。seed43固定及共享log在旧4090主机，其他7组在新4090主机；软件主要版本与共同初始化已核对，但驱动/硬件差异仍是限制。每组计时含训练、开发集验证及checkpoint保存，排除构建；并行运行且存在断连/停机，不是隔离硬件速度或完整日历wall-clock。参数量不等于FLOPs；RoPE可学频率与固定频率的整体渐近计算阶相同。</p><p>未对封存测试结果进行模型选择。所有18个final/dev-best checkpoint在测试评分前锁定。完整PartB报告仍待测试、全部生成文本、长度、检索及频率干预评估。</p><p><a href="summary.csv">CSV</a> · <a href="results.json">JSON</a> · <a href="figures/loss.svg">SVG曲线</a></p>'
(out/'report.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>RoPE开发集阶段报告</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:36px auto;padding:20px;color:#172033}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:9px;border-bottom:1px solid #dce2ea;text-align:left}th{background:#eef2f7}h1,h2{line-height:1.3}a{color:#2563eb}</style>'+body+'</html>')
print(json.dumps({'statistics':stats,'paired_deltas':deltas,'report':str(out/'report.html')},indent=2))
