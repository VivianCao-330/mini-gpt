import json,statistics,html
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');d=json.loads((out/'length_diagnostics.json').read_text());fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
for k in ('rope_fixed','rope_learnable','rope_random_learnable'):
 a=np.array([[r['mean_nll'] for r in d['runs'] if r['condition']==k and r['context']==T] for T in (128,256,512,1024)]);ax.errorbar((128,256,512,1024),a.mean(1),yerr=a.std(1,ddof=1),marker='o',label=k,capsize=3)
ax.set(xscale='log',xlabel='Input context tokens',ylabel='NLL on identical last 64 targets',title='Exploratory length diagnostic · 6 long validation stories\nMean ± sample SD across 3 seeds; training context 128');ax.set_xticks((128,256,512,1024),('128','256','512','1024'));ax.legend();ax.grid(alpha=.2)
for ext in ('png','svg'):fig.savefig(out/f'length_diagnostics.{ext}',dpi=170)
s='<meta charset="utf-8"><title>Length diagnostic</title><style>body{font:17px system-ui;max-width:1050px;margin:40px auto;line-height:1.7}img{width:100%}td,th{border:1px solid #ccc;padding:10px}table{border-collapse:collapse}</style><h1>长度诊断：同一目标，不同上文长度</h1><img src="length_diagnostics.png"><p>只选择验证集中长度至少1025的6篇故事，不跨文档边界。每篇的最后64个目标token固定，分别提供128/256/512/1024个输入token。模型训练context为128，超过128均为分布外长度；本结果不能当作训练过长上下文的模型成绩，也不是独立test。</p><table><tr><th>条件</th><th>128</th><th>256</th><th>512</th><th>1024</th></tr>'
for k in ('rope_fixed','rope_learnable','rope_random_learnable'):
 s+='<tr><td>'+k+'</td>'+''.join(f"<td>{statistics.mean(r['mean_nll'] for r in d['runs'] if r['condition']==k and r['context']==T):.5f}</td>" for T in (128,256,512,1024))+'</tr>'
s+='</table><p>当前证据不支持随机初始化模型有更好长度外推：它在这6篇故事的128输入下最好，但1024输入下最差。标准初始化可学习组在1024输入下相对较好，不过三者均明显退化。样本极小且按长度选择，不能作总体排名或统计显著性结论。</p><h2>位置平移数值检查</h2>'
for delta in (512,10000):s+=f"<p>整体位置平移{delta}：九个模型最大logit绝对差 {max(r['max_logit_abs_difference'] for r in d['position_shift_checks'] if r['position_shift']==delta):.8g}。</p>"
s+='<p>RoPE数学上只依赖相对位置；浮点三角函数会随大位置偏移出现数值误差。此检查不是检索能力或长度泛化的测试，不能将误差直接归为算法失效。全部原始逐文档NLL和逐模型偏移结果见JSON。</p>'
(out/'length_report.html').write_text(s)
