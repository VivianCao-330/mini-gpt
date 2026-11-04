from pathlib import Path
import json,statistics as st,hashlib,html,re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
A=Path('/Users/caovivian/Documents/Codex/2026-10-26/referenced-chatgpt-conversation-this-is-an/outputs/mini-gpt/results/rope_week4_20261104');E=A/'confirmation_evaluation_20261104';D=E/'final_report'
methods=['fixed','lerope_style','original_random_layer_direct'];labels=['Fixed RoPE','Shared-log RoPE','Random-layer RoPE'];colors=['#2474a8','#cf7928','#278351'];seeds=[43,44,45]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
load=lambda f:json.loads((E/f).read_text());t=load('sealed_test/test_results.json')['runs'];length=load('length/length_results.json')['runs'];freq=load('frequency/interventions.json')['runs']
fig,ax=plt.subplots(1,3,figsize=(15,4.6));offsets=[-.16,0,.16]
for m,label,c,off in zip(methods,labels,colors,offsets):
 y=[next(r['nll'] for r in t if r['method']==m and r['seed']==s and r['choice']=='final') for s in seeds];ax[0].scatter(np.arange(3)+off,y,color=c,label=label,s=40)
 vals=[[r['mean_nll'] for r in length if r['method']==m and r['context']==ctx] for ctx in [128,256,512,1024]]
 ax[1].errorbar(np.arange(4)+off/3,[st.mean(v) for v in vals],yerr=[st.stdev(v) for v in vals],color=c,label=label,marker='o',capsize=3,lw=1.3)
 v=[r['delta_vs_trained'] for r in freq if r['method']==m and r['intervention']=='initialization_reset'];k=methods.index(m);ax[2].bar(k,st.mean(v),color=c,alpha=.8,width=.6);ax[2].errorbar(k,st.mean(v),yerr=st.stdev(v),fmt='none',color='black',capsize=4);ax[2].scatter(np.array([-.12,0,.12])+k,v,color='black',s=13,zorder=3)
ax[0].set(title='(a) Independent test: final checkpoints',xlabel='Training seed',ylabel='Test NLL (nats/token)',xticks=range(3),xticklabels=seeds)
ax[1].set(title='(b) Matched-target context evaluation',xlabel='Context length (tokens)',ylabel='Target NLL (nats/token)',xticks=range(4),xticklabels=[128,256,512,1024])
ax[2].set(title='(c) Reset to initial frequencies',ylabel='Change in development NLL (nats/token)',xticks=range(3),xticklabels=['Fixed','Shared-log','Random-layer']);ax[2].axhline(0,color='#555',lw=.7)
for a in ax:a.grid(axis='y',alpha=.2);a.set_axisbelow(True)
handles,leg=ax[0].get_legend_handles_labels();fig.legend(handles,leg,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.02),frameon=False);fig.tight_layout(rect=(0,.05,1,.92));fig.text(.5,.015,'Panels (b,c): mean ± sample SD across 3 training seeds; panel (b): 39 matched documents. Black points in (c): individual seeds.',ha='center',fontsize=9)
for ext in ['png','svg']:fig.savefig(E/f'integrated_analysis/evaluation.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
# Loss curves: no smoothing, full training history, explicit zoom for development panels.
fig,ax=plt.subplots(2,3,figsize=(14,7.7),sharex=True)
for j,seed in enumerate(seeds):
 for m,label,c in zip(methods,labels,colors):
  p=A/'run_logs'/f'{m}_seed{seed}_lr0.001'/'loss.jsonl';r=[json.loads(s) for s in p.read_text().splitlines()];steps=[x['step'] for x in r]
  ax[0,j].plot(steps,[x['train_main_loss'] for x in r],color=c,lw=1.2,label=label)
  ax[1,j].plot(steps,[x['dev_main_loss'] for x in r],color=c,lw=1.2,label=label)
 ax[0,j].set_title(f'Training seed {seed}');ax[1,j].set_xlabel('Optimizer updates');ax[1,j].set_ylim(.98,1.55)
 for a in ax[:,j]:a.grid(alpha=.2);a.set_xticks([0,10000,20000,30000,36000]);a.set_xticklabels(['0','10k','20k','30k','36k'])
ax[0,0].set_ylabel('Training minibatch NLL (nats/token)');ax[1,0].set_ylabel('Development NLL (nats/token)')
handles,leg=ax[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='upper center',ncol=3,frameon=False);fig.tight_layout(rect=(0,.07,1,.95));fig.text(.5,.025,'Top: logged pre-update minibatches. Bottom: fixed 20-batch post-update development evaluation; y-axis restricted to [0.98, 1.55].',ha='center',fontsize=9)
for ext in ['png','svg']:fig.savefig(E/f'development_report/figures/loss.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
# Frequency descriptors: count effective entries consistently, including repeated shared values.
d=load('frequency/descriptive.json');fig,ax=plt.subplots(2,3,figsize=(14,7.4),sharex=True)
for j,seed in enumerate(seeds):
 for m,label,c in zip(methods,labels,colors):
  r=next(x for x in d['runs'] if x['method']==m and x['seed']==seed)['trajectory'];x=[z['step'] for z in r]
  ax[0,j].plot(x,[z['mean_absolute_change'] for z in r],color=c,label=label,lw=1.3);ax[1,j].plot(x,[z['negative'] for z in r],color=c,label=label,lw=1.3)
 ax[0,j].set_title(f'Training seed {seed}');ax[1,j].set_xlabel('Optimizer updates');ax[0,j].set_ylim(-.001,.035);ax[1,j].set_ylim(-1, max(z['negative'] for run in d['runs'] for z in run['trajectory']) + 3)
 for a in ax[:,j]:a.grid(alpha=.2);a.set_xticks([0,10000,20000,30000,36000]);a.set_xticklabels(['0','10k','20k','30k','36k'])
ax[0,0].set_ylabel('Mean absolute frequency change\n(radians/token)');ax[1,0].set_ylabel('Negative effective frequency entries\n(out of 256 layer–dimension entries)')
handles,leg=ax[0,0].get_legend_handles_labels();fig.legend(handles,leg,loc='upper center',ncol=3,frameon=False);fig.tight_layout(rect=(0,.07,1,.95));fig.text(.5,.02,'Descriptors use 8 layers × 32 frequencies. Shared values are repeated across layers; counts do not denote independent parameters.',ha='center',fontsize=9)
for ext in ['png','svg']:fig.savefig(E/f'frequency/trajectory.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
# Table nomenclature, figure captions, units and statistical scope.
p=A/'REPORT.md';s=p.read_text();s=s.replace('## 3. 实验组织\n','## 3. 实验组织\n\n图表统一使用以下简称：**Fixed RoPE** 表示固定标准频率；**Shared-log RoPE** 表示标准初值、全层共享 log 参数化；**Random-layer RoPE** 表示逐层独立随机初值、逐层独立 direct 参数化。NLL 均使用自然对数，以 nats/token 计。\n')
s=s.replace('| 固定标准频率 |','| Fixed RoPE |').replace('| 标准初值、全层共享 log |','| Shared-log RoPE |').replace('| 随机初值、逐层独立 direct |','| Random-layer RoPE |')
s=s.replace('| 方案 | seed43 | seed44 | seed45 | 均值 ± 样本标准差 |','**表 1. 最终 checkpoint 的独立测试 NLL（nats/token）。**\n\n| 方案 | Seed 43 | Seed 44 | Seed 45 | 均值 ± seed 间样本标准差 |')
s=s.replace('![测试、匹配目标长度评估与初值复位](confirmation_evaluation_20261104/integrated_analysis/evaluation.png)','![独立测试、匹配目标长度评估和频率初值复位](confirmation_evaluation_20261104/integrated_analysis/evaluation.png)\n\n**图 1. 三种 RoPE 配方的预测与干预结果。** (a) 三个训练 seed 的最终测试 NLL，横向偏移仅用于区分方法，不表示额外 seed。(b) 39 篇符合长度条件的故事上，相同末尾 64 个目标 token 的 NLL。(c) 保持其他权重不变，将频率恢复至真实初值后的开发 NLL 增量；黑点为各 seed。(b)、(c) 的误差线均为三个训练 seed 的样本标准差，不是置信区间。图中差值不构成显著性结论。')
s=s.replace('| 对照 → 改动 | Δ开发NLL | 后端 |','**表 2. 单 seed 短训练的探索性因素对照。** Δ 为改动条件减去对照条件；指标单位为 nats/token。\n\n| 对照 → 改动 | Δ开发 NLL | 对照后端 → 改动后端 |')
s=s.replace('| 方案 | 恢复真实初值ΔNLL | 改回标准频率ΔNLL | 打乱频率ΔNLL | 慢半归零ΔNLL | 快半归零ΔNLL |','**表 3. 频率干预的开发 NLL 增量（三 seed 均值，nats/token）。** 各干预减去同一模型未干预值；正数表示性能下降。慢半与快半按每层训练后频率绝对值排序定义。\n\n| 方案 | 真实初值复位 | 标准频率复位 | 频率排列 | 慢半频率归零 | 快半频率归零 |')
s=s.replace('![训练期间频率变化](confirmation_evaluation_20261104/frequency/trajectory.png)','![有效频率的训练轨迹](confirmation_evaluation_20261104/frequency/trajectory.png)\n\n**图 2. 有效频率相对初始化的变化。** 上排为 8 层 × 32 个层—维度条目的平均绝对变化，下排为负频率条目数。共享方案的相同频率在各层重复计入，因此 256 个条目不等于 256 个独立参数。负频率数不作为发散或性能优劣指标；三列使用相同坐标范围。')
s=s.replace('| Context | 固定 | 共享log | 随机 |','**表 4. 匹配目标的上下文长度评估（三 seed 平均 NLL，nats/token）。** 所有行使用相同 39 篇故事及各故事相同 64 个目标 token。\n\n| 上下文长度（token） | Fixed RoPE | Shared-log RoPE | Random-layer RoPE |')
s=s.replace('| 方案 | 总参数 | 可训练参数 | 可训练频率参数 |','**表 5. 模型参数量（个）。**\n\n| 方案 | 总参数 | 可训练参数 | 可训练频率参数 |')
s=s.replace('![训练与开发集损失](confirmation_evaluation_20261104/development_report/figures/loss.png)','![训练与开发集负对数似然](confirmation_evaluation_20261104/development_report/figures/loss.png)\n\n**图 3. 三个训练 seed 的训练与开发 NLL 轨迹。** 上排为日志中记录的更新前 minibatch 值，下排为更新后固定 20-batch 开发评估；曲线未平滑。下排纵轴限定在 [0.98, 1.55] 以显示后期差异，超出范围的早期开发值未显示，完整日志保留。这些曲线不是训练集与开发集在相同固定样本上的直接比较。')
p.write_text(s)
# Same Markdown renderer used for synchronized HTML; retains local link semantics.
def inline(text,prefix=''):
 text=html.escape(text)
 def link(m):
  target=m[3] if m[3].startswith(('http:','https:','#')) else prefix+m[3]
  return '<img alt="'+m[2]+'" src="'+target+'">' if m[1] else '<a href="'+target+'">'+m[2]+'</a>'
 text=re.sub(r'(!?)\[([^\]]+)\]\(([^)]+)\)',link,text);text=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',text);return re.sub(r'`([^`]+)`',r'<code>\1</code>',text)
def render(prefix):
 lines=s.splitlines();out=[];i=0
 while i<len(lines):
  line=lines[i]
  if not line.strip():i+=1;continue
  if line.startswith('|'):
   rows=[]
   while i<len(lines) and lines[i].startswith('|'):rows.append([x.strip() for x in lines[i].strip('|').split('|')]);i+=1
   out.append('<table><thead><tr>'+''.join('<th>'+inline(x,prefix)+'</th>' for x in rows[0])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+inline(x,prefix)+'</td>' for x in r)+'</tr>' for r in rows[2:])+'</tbody></table>');continue
  if line.startswith('- '):
   items=[]
   while i<len(lines) and lines[i].startswith('- '):items.append('<li>'+inline(lines[i][2:],prefix)+'</li>');i+=1
   out.append('<ul>'+''.join(items)+'</ul>');continue
  m=re.match(r'^(#{1,6}) (.*)',line);out.append(f'<h{len(m[1])}>{inline(m[2],prefix)}</h{len(m[1])}>' if m else '<p>'+inline(line,prefix)+'</p>');i+=1
 return '<!doctype html><html lang="zh"><meta charset="utf-8"><title>随机初始化可学习 RoPE：效果、机制与局限</title><style>body{font:16px/1.75 system-ui;max-width:1120px;margin:35px auto;padding:0 22px;color:#172238}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ccd5df;padding:8px;text-align:left}th{background:#edf2f7}img{max-width:100%}h1,h2{line-height:1.3}a{color:#175fa4}</style><body>'+''.join(out)+'</body></html>'
(A/'REPORT.html').write_text(render(''));(D/'report.html').write_text(render('../../'))
# Preserve plotting source and explicitly record interval semantics.
script=Path(__file__);dest=E/'figures_editorial.py'
if script.resolve()!=dest.resolve():dest.write_text(script.read_text())
audit=dict(method_labels=dict(zip(methods,labels)),nll_unit='nats/token',error_bars='Sample SD across3 training seeds, not confidence intervals',length_documents=39,loss_smoothing=False,dev_plot_ylim=[.98,1.55],frequency_entries=256,figures=['integrated_analysis/evaluation','frequency/trajectory','development_report/figures/loss'])
(E/'figure_definitions.json').write_text(json.dumps(audit,indent=2))
for target in re.findall(r'\]\(([^)]+)\)',s):
 if not target.startswith(('https:','http:','#')):assert (A/target).exists(),target
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=D/'artifact_audit.json';d=json.loads(p.read_text());d['deliverable_sha256']={x.name:sha(x) for x in D.iterdir() if x.is_file() and x!=p};d['checks']['figure_table_consistency_reviewed']=True;p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
p=A/'archive_manifest.json';d=json.loads(p.read_text());d['files']={str(x.relative_to(A)):sha(x) for x in A.rglob('*') if x.is_file() and x!=p};p.write_text(json.dumps(d,ensure_ascii=False,indent=2))
print('Regenerated3 figures in PNG/SVG; captions, tables and HTML synchronized.')
