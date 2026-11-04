from pathlib import Path
import json,csv,statistics as st,html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');E=O/'confirmation_evaluation_20261104';D=E/'integrated_analysis';D.mkdir(exist_ok=True)
load=lambda p:json.loads((E/p).read_text());methods=['fixed','lerope_style','original_random_layer_direct'];labels=['Fixed','Shared log','Random layer direct']
t=load('sealed_test/test_results.json')['runs'];length=load('length/length_results.json')['runs'];freq=load('frequency/interventions.json')['runs'];g=load('generation/raw_samples.json')['samples'];ret=load('retrieval/retrieval_results.json')['runs']
summary=[]
for m in methods:
 r=[x for x in t if x['method']==m and x['choice']=='final'];v=[x['nll'] for x in r];texts=[x for x in g if x['method']==m and x['checkpoint_choice']=='final']
 summary.append(dict(method=m,test_mean=st.mean(v),test_sample_sd=st.stdev(v),per_seed={str(x['seed']):x['nll'] for x in r},text_count=len(texts),word_trigram_repetition=st.mean(x['word_trigram_repetition'] for x in texts),eos_count=sum(x['ended_at_eos'] for x in texts)))
pairs=[]
for base in methods[:2]:
 for seed in (43,44,45):
  lookup=lambda m:next(x['nll'] for x in t if x['method']==m and x['seed']==seed and x['choice']=='final')
  pairs.append(dict(seed=seed,comparison='random_minus_'+base,delta=lookup(methods[2])-lookup(base)))
short=list(csv.DictReader((O/'protocol_gpu_live/summary.csv').open()));short=[r for r in short if r['stage']!='primary_confirmation']
with (D/'short_experiments.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=short[0].keys());w.writeheader();w.writerows(short)
# Materialize reused fixed/original conditions omitted by old presentation CSV; preserve provenance.
mechanism=[dict(r) for r in short if r['stage']=='factorial_mechanism_discovery']
for origin,alias in [('fixed','standard_frozen'),('original_random_layer_direct','original_random_layer_direct')]:
 r=dict(next(r for r in short if r['stage']=='primary_lr_screen' and r['method']==origin and float(r['peak_lr'])==.0003));r.update(method=alias,is_reused='True',stage='factorial_mechanism_discovery');mechanism.append(r)
assert len(mechanism)==11
with (D/'mechanism_11_conditions.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=mechanism[0].keys());w.writeheader();w.writerows(mechanism)
result=dict(status='quantitative_complete_qualitative_review_and_cost_audit_pending',test_summary=summary,paired_deltas=pairs,mechanism_conditions=mechanism,limitations=['3 confirmation seeds only','Mechanism trials use one seed and mixed CPU/MPS/CUDA backends','Acute intervention measures coadaptation not initialization superiority','39 eligible length documents only','Qualitative review of every generated sample not yet complete'])
(D/'analysis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
fig,ax=plt.subplots(1,3,figsize=(15,4))
for m,label in zip(methods,labels):
 rr=[x for x in t if x['method']==m and x['choice']=='final'];ax[0].plot([x['seed'] for x in rr],[x['nll'] for x in rr],'-o',label=label)
 ax[1].plot([128,256,512,1024],[st.mean(x['mean_nll'] for x in length if x['method']==m and x['context']==c) for c in [128,256,512,1024]],'-o',label=label)
 ax[2].bar(label,st.mean(x['delta_vs_trained'] for x in freq if x['method']==m and x['intervention']=='initialization_reset'))
ax[0].set(title='Independent test: final models',xlabel='Training seed',ylabel='Token-weighted NLL');ax[1].set(title='Matched last64 targets / 39 stories',xlabel='Context tokens',ylabel='NLL');ax[2].set(title='Reset to actual initial frequency',ylabel='Development NLL increase')
for a in ax:a.grid(alpha=.2)
ax[0].legend(fontsize=7);ax[2].tick_params(axis='x',labelsize=8);fig.tight_layout();fig.savefig(D/'evaluation.png',dpi=160);fig.savefig(D/'evaluation.svg');plt.close(fig)
def table(headers,rows):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in rows)+'</table>'
page='''<!doctype html><meta charset="utf-8"><title>RoPE 综合量化分析</title><style>body{font:16px/1.7 system-ui;max-width:1100px;margin:32px auto}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}img{width:100%}.note{background:#fff2d3;padding:12px}</style><h1>RoPE 综合量化分析</h1><p class="note">全部量化评估完成；432文本的逐项定性审阅、完整成本审计与最终交付检查尚未完成，不标记TaskB已完成。</p><p>随机逐层direct方案独立测试平均最好，但仅三个seed，优势微小且seed44未胜出。不能宣称稳定改善人类文本质量或超过原论文LeRoPE。</p><img src="evaluation.png">'''
page+='<h2>独立测试</h2>'+table(['方法','平均NLL','样本SD'],[(x['method'],f"{x['test_mean']:.9f}",f"{x['test_sample_sd']:.9f}") for x in summary])
page+='<h2>机制消融：固定LR0.0003、seed42、5000步</h2>'+table(['条件','末段平均dev NLL','复用'],[(x['method'],x['late_dev_mean'],x['is_reused']) for x in mechanism])
page+='<p>随机各层独立初值方案在短跑不是最佳；随机共享direct、随机冻结、随机共享log接近。没有证据支持“增加逐层自由度必然更好”。这些是单seed且跨设备的探索性比较，不能从极小差值确认某一因素的因果收益。random_layer_direct机制条件各层初值相同，而original_random_layer_direct逐层独立，须严格区分。</p>'
page+='<h2>频率干预</h2>'+table(['方案','干预','平均Δdev NLL'],[(m,i,f"{st.mean(x['delta_vs_trained'] for x in freq if x['method']==m and x['intervention']==i):.6f}") for m in methods for i in ['initialization_reset','standard_reset','within_layer_permutation','slowest_half_zero','fastest_half_zero']])
page+='<p>复位损害说明频率与其他参数共适应；不能解释成从头使用标准频率训练一定更差。固定组复位Δ=0通过负对照。三种方法都更依赖本诊断中的快半频率，但归零会大幅改变相位，不能直接推论慢频率无用。</p>'
page+='<h2>文本与检索</h2>'+table(['方案','final样本数','平均word三元组重复','EOS结束数'],[(x['method'],x['text_count'],f"{x['word_trigram_repetition']:.6f}",x['eos_count']) for x in summary])
page+='<p>432份包含final和dev-best；其中部分checkpoint权重/输出相同，不应当作432个独立训练重复。大多数样本达128token上限，完整叙事质量仍需审阅。检索近距离控制有失败且加入干扰后普遍较差，不足以隔离位置编码能力。</p><h2>原始证据与交付索引</h2><ul><li><a href="analysis.json">量化分析JSON与逐seed差值</a></li><li><a href="mechanism_11_conditions.csv">全部11个机制条件</a></li><li><a href="../generation/blind_review.html">全部生成文本</a></li><li><a href="../research_delivery.html">proposal、实验树、训练曲线与核验索引</a></li></ul>'
(D/'report.html').write_text(page)
print(D/'report.html')
