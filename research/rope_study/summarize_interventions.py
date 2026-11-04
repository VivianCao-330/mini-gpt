import json,csv,html,statistics
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');d=json.loads((out/'frequency_interventions.json').read_text());assert d['status']=='completed'
kinds=('rope_fixed','rope_learnable','rope_random_learnable');keys=('initialization_reset','standard_reset','within_layer_permutation','slowest_half_zero','fastest_half_zero')
fig,ax=plt.subplots(figsize=(12,5),layout='constrained');x=np.arange(len(keys))
for i,k in enumerate(kinds):
 a=np.array([[r['delta_vs_trained'] for r in d['runs'] if r['condition']==k and r['intervention']==key] for key in keys]);ax.bar(x+(i-1)*.24,a.mean(1),.24,yerr=a.std(1,ddof=1),label=k,capsize=3)
ax.set_xticks(x,keys,rotation=12);ax.set(ylabel='Validation loss increase vs original trained model',title='Evaluation-only frequency interventions · mean ± sample SD across 3 seeds');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
for ext in ('png','svg'):fig.savefig(out/f'frequency_interventions.{ext}',dpi=170)
s='<meta charset="utf-8"><title>Frequency mechanism audit</title><style>body{font:17px system-ui;max-width:1150px;margin:40px auto;line-height:1.7}img{width:100%}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}</style><h1>频率干预：模型究竟依赖什么？</h1><img src="frequency_interventions.png"><p>9个已训练checkpoint，6种评估状态，共54次验证；每次20个固定batch，同seed窗口一致。未训练，未改checkpoint或用户model.py。原始状态与既有CSV重新核对。三个seed的样本标准差不是置信区间。</p><table><tr><th>条件</th><th>干预</th><th>平均loss增加</th><th>样本SD</th></tr>'
for k in kinds:
 for key in keys:
  vals=[r['delta_vs_trained'] for r in d['runs'] if r['condition']==k and r['intervention']==key];s+=f'<tr><td>{k}</td><td>{key}</td><td>{statistics.mean(vals):.6f}</td><td>{statistics.stdev(vals):.6f}</td></tr>'
s+='</table><p>initialization_reset恢复各自初始频率：随机组恢复实际保存的随机值，其余恢复标准RoPE；standard_reset所有模型恢复标准值。permutation在每层内部重新分配已训练频率到通道；zero按每层训练后频率绝对值排名选半数，置零保留通道，只取消旋转。</p><p>解释边界：重置/打乱后的退化说明当前权重依赖频率与通道的配合，不能证明联合训练优于另一种初始化训练。各模型高低频分界不同，因此“半数”不表示相同数值频率范围。旧验证集已用于模型选择，此处是探索性机制诊断，不是独立泛化证据。</p><p>初步观察：固定RoPE慢频半数置零影响很小；可学习模型对慢频段更敏感。差异值得在控制训练策略、匹配频段和独立任务上验证，暂不认定为新机制或优势。</p>'
(out/'frequency_mechanism_report.html').write_text(s)
with (out/'frequency_interventions.csv').open('w',newline='') as f:
 fields=('seed','condition','intervention','validation_main_loss','delta_vs_trained');w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(d['runs'])
print('Report saved')
