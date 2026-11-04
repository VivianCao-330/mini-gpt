from pathlib import Path
import json,html
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O=Path('/Users/caovivian/Documents/Codex/2026-11-02/referenced-chatgpt-conversation-this-is-an/outputs/rope_research');E=O/'confirmation_evaluation_20261104'
d=json.loads((E/'frequency/descriptive.json').read_text());fig,axes=plt.subplots(2,3,figsize=(15,8))
for r in d['runs']:
 j=[43,44,45].index(r['seed']);s=r['trajectory'];x=[z['step'] for z in s]
 axes[0,j].plot(x,[z['mean_absolute_change'] for z in s],label=r['method'])
 axes[1,j].plot(x,[z['negative'] for z in s],label=r['method'])
for j in range(3):
 axes[0,j].set_title(f'Seed {43+j}');axes[0,j].set_ylabel('Mean absolute change from initial frequency');axes[1,j].set_ylabel('Negative effective frequency entries');axes[1,j].set_xlabel('Optimizer steps')
 for ax in axes[:,j]:ax.grid(alpha=.2)
axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(E/'frequency/trajectory.png',dpi=160);fig.savefig(E/'frequency/trajectory.svg');plt.close(fig)
proposal=[('Question','在相同训练 token 数与 optimizer updates、相同普通权重与数据顺序、每个方法相同学习率搜索预算下，各层独立随机初始化的可学习 RoPE 是否优于固定频率及标准初始化共享 log 频率？'),('Why','检验固定几何频率是否为该小语言模型的有效先验，以及增加频率自由度是否带来可复现收益。'),('Prior','比较对象为标准 RoPE 与受 LeRoPE 启发的共享 log 频率。这里不是原论文完整复现，相关工作证据另附，不能称打败 LeRoPE。'),('Hypothesis','随机初始化并逐层学习可能获得更合适的频率，但也可能损失先验或增加优化方差。主结果必须允许该假设被否定。'),('Mechanism','初始化、跨层共享和 direct/log 参数化都改变频率表示与优化；短实验逐因素对照，确认实验比较整体方案，二者不能混为单因素因果结论。'),('Baseline','固定标准 RoPE；标准初始化全层共享 log 可学习频率。三方法各进行 3 个学习率筛选。'),('Controlled experiment','9 个 seed42 学习率筛选；11 个机制条件复用其中3组、额外8组；3方法×seed43/44/45，共9个确认。普通初始权重配对，实际频率初值留档，数据顺序与开发窗口核验。'),('Measurement','主要终点：冻结5000篇测试故事上 final 模型的 token-weighted NLL；dev-best 为次要终点。报告逐seed配对差值、均值与样本SD；生成文本、长度与检索分别报告，不用loss代替人类偏好。'),('Falsification','若随机方案测试集无一致优势，不能支持稳定改善；若均值更差则不支持本设置收益。频率复位无损说明当前诊断下缺少依赖证据；复位有损仅说明共适应，不能证明随机初始化优越。未预注册最小实用效应阈值，不事后发明通过标准。'),('Budget','实际26个独立训练：17×5000 + 9×36000 = 409000 updates，按4096 tokens/update共1,675,264,000次token处理（非独立token）。确认预算由72000修订为36000，已有修订记录。GPU小时应按两实例实际运行区间汇总；并行trial时长不可相加冒充租用时长。无需新增训练。')]
body=''.join('<dt>'+html.escape(k)+'</dt><dd>'+html.escape(v)+'</dd>' for k,v in proposal)
page='''<!doctype html><meta charset="utf-8"><title>RoPE Week4 PartB 研究交付索引</title><style>body{font:16px/1.65 system-ui;max-width:1000px;margin:36px auto;color:#172235}h1,h2{line-height:1.25}dt{font-weight:700;margin-top:10px}dd{margin-left:0}a{color:#1261b5} .note{background:#fff6d9;padding:15px}img{width:100%}@media print{.proposal{font-size:10px;line-height:1.3}.proposal dt{margin-top:5px}.proposal{break-after:page}}</style><h1>RoPE Week 4 Part B</h1><p class="note">研究收尾进行中。本文件是对已冻结协议及修订的回溯整理，不冒充训练前新写的 proposal；最终测试、文本与干预结论尚待全部评估完成。</p><section class="proposal"><h2>一页 Proposal</h2><dl>'''+body+'''</dl></section><h2>可证伪实验树</h2><ol><li>学习率是否造成不公平？→ 每方法3个LR、同样5000步，按固定开发末段窗口选取；测试集不参与。</li><li>收益来自初始化、共享还是参数化？→ 11个机制条件、其中3组复用；固定LR探索对照，单seed结果不当作确认性结论。</li><li>短跑结果是否跨seed及较长训练成立？→ 9组36000步确认。三seed开发集随机方案仅2/3胜出，平均优势很小，因此保留不确定性。</li><li>是否泛化、是否有文本价值？→ 锁定final/dev-best后独立测试；432个固定prompt/采样seed文本；匹配target长度评估；带近距离对照的检索任务。</li><li>学到的频率是否被利用？→ 同20开发batch训练频率/初值复位/标准复位/排列/慢半归零/快半归零，区分依赖与优越性。</li><li>若未观察到稳定收益 → 报告失败边界与小样本局限，不追着测试结果调参或追加训练。</li></ol><h2>现有结果与可复现文件</h2><ul><li><a href="development_report/report.html">已核验开发集报告、参数与耗时</a></li><li><a href="development_report/summary.csv">逐试验 CSV</a> / <a href="development_report/results.json">原始汇总 JSON</a></li><li><a href="frequency/descriptive.json">频率初末值与全训练轨迹</a> / <a href="frequency_intervention_plan.json">当前九组干预规范</a></li><li><a href="pretest_selection_lock.json">测试前 checkpoint 选择锁</a> / <a href="execution.json">九组真实路径索引</a></li><li><a href="../related_work_comparison.html">既有相关工作对比</a></li></ul><h2>频率轨迹</h2><img src="frequency/trajectory.png"><p>随机direct方案每seed有256个逐层频率；shared log曲线中的逐层重复值不代表256个独立参数。负频率在direct参数化中允许存在，不等于数值发散；全部记录均须单独核验有限性。</p><h2>尚未完成的交付</h2><p>完整测试统计、432文本逐项审阅、长度和检索结论、54组频率干预结果、全部17短试验机制对比、两机器GPU实际成本汇总、最终可证伪结论。完成前不标记Task B完成。</p>'''
(E/'research_delivery.html').write_text(page)
(E/'proposal.json').write_text(json.dumps(dict(retrospective=True,fields=dict(proposal)),ensure_ascii=False,indent=2))
print(E/'research_delivery.html')
