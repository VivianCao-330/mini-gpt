# 实验原始记录

下表是本地保存的证据归档。公开仓库提供长期报告及其图表。

每份归档按研究问题组织。包内沿用原实验路径，包含协议、配置、逐次运行指标和研究时使用的源文件。每个包的 `CONTENTS.json` 记录成员大小与 SHA-256。训练种子、pilot 与备份的身份以原 manifest 为准。

| 研究 | 原始记录 |
|---|---|
| 原始受控模型、设计图与早期验证 | `baselines.records.zip` |
| 现代组件筛选与确认 | `modern_components.records.zip` |
| FFN、tying、GQA、norm、window、MTP 和 KV cache | `component_comparisons.records.zip` |
| QK norm × 学习率 | `qk_norm_lr.records.zip` |
| MoE 对 dense，含正式与先导 | `moe.records.zip` |
| Warmup、衰减、梯度裁剪与阈值复验 | `training_recipe.records.zip` |
| 可学习频率、干预与距离探针 | `frequency_rope.records.zip` |
| QK 幅度门与常数替换 | `qk_radial.records.zip` |
| Quarter-cosine 原研究及 30K 复验 | `cosine_schedules.records.zip` |
| 模型尺寸、FLOPs 与三种优化器 | `scaling_optimizers.records.zip` |
| 数据池大小，AdamW 和 Muon 两套配方 | `data_pool.records.zip` |
| 计算精度、attention、整步 profiling 与教程验证 | `systems.records.zip` |
| 408M 预训练、执行对照、生成诊断与 Pythia 六类英文推理对照 | `pretraining_408m.records.zip` |
| [408M 后训练、LoRA 与阶段收尾](#408m-后训练) | `posttraining_408m.records.zip` |
| bAbI 单事实地点追踪与生成 | `capabilities.records.zip` |
| 历史登记、恢复映射、存储核验及回归记录 | `provenance.records.zip` |

归档位置与历史路径别名（`catalog.json`） · 权重位置及加载配置（`../../weights/index.json`） · 语料成员与哈希（`../../data/corpora.json`）

新证据更新所属归档和对应的长期报告。查看原始数据可直接读取 ZIP 成员，无需解压整套实验。

## 408M 语料续训对照

`pretraining_408m.records.zip` 的 `results/training/pretraining_20261114/REPORT.md` 汇总 6B 预训练、续训语料比较、Pythia 与国内 Base 同题复评。A/B/C 与 Qwen 的比较表见本地 [独立实验复盘 PDF](../base_evaluation_retrospective.pdf) 第 4 页。

`pretraining_408m.records.zip` 中的 `results/training/pretraining_20261114/corpus-continuation-20261119/` 保存三组续训协议、训练配置、分片清单、数据校验回执、终点归档回执，以及原版和三组的固定验证 CE、逐题评分及原始续写。AutoDL 的执行目录为 `/root/autodl-tmp/corpus-continuation-20261119`。

`ab-selection/` 与 `ab-selection-balanced/` 保存两轮 A/B 选模的冻结题库、评分代码、运行协议、逐题结果和选中权重哈希。后训练选中的是 A 组第 3,052 步，权重位于执行目录下的 `runs/fineweb-edu/checkpoint_latest.pt`。

迁移只新增了本地 A 终点副本。迁移清单记录了该权重、已有 tokenizer 和两个验证分片的哈希，也记录了本地 CPU 前向与零初始化 Q/V LoRA 的一致性检查。[迁移清单](../../weights/pretraining-fineweb-edu-408m/corpus-a-6.2b/migration.json)

`qwen-reference/` 保存 Qwen3.5-9B-Base 的官方 revision、四份分片哈希、原始续写、同题结果和五份近期权重比较。归档还包含本地迁移清单的副本。

## 408M 后训练

[独立实验复盘 PDF](../base_evaluation_retrospective.pdf) 的「408M 后训练详录」从第 11 页开始，包含早期 SFT、LoRA、训练数据谱系、6K 对照与评估匹配审计。可编辑原稿保存在 `posttraining_408m.records.zip` 的 `results/posttraining/reports/posttraining-report-20261120.md`。A 终点的本机 MPS 短跑保存在 `corpus-a-mps-pilot-20261120/`，含数据、逐步指标、GPU 实测和归档回执。下表的成员路径相对于归档内的 `results/posttraining/`。

各轮训练数据的标签、原始来源与数量见独立复盘 PDF 第 6–7 页。

旧 6K 与改版 6K 的续训对照见独立复盘 PDF 第 8 页。改版的 [2,400 条替换行](../../data/sft-a-6k-paired-20261120/replacements.jsonl) 含原行索引与来源标签。与旧 6K 合并时，保留其余 3,600 行。两份读入清单和实际监督 token 数随归档留存。

训练与评估题的匹配审计见独立复盘 PDF 第 9 页。完整配对、原始模型输出、审计脚本及统计在 `corpus-a-sft-data-ablation-20261120/alignment-audit/`。

独立复盘 PDF 第 10 页记录了 SFT 判断如何随实测结果变化。

五项目标 SFT 的批次与顺序对照见独立复盘 PDF 第 26 页。第 125 步为固定终点，每 25 步在开发集复评五项。训练队列状态见 [queue_state.json](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/queue_state.json)，协议见 [protocol.json](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/protocol.json)。四个分支已完成。[终点及开发集汇总](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/comparison.json)包括五项指标、每 25 步的结果及实测速率。可编辑结果摘要在后训练归档的 `results/posttraining/reports/sft-scheduling-results-20261120.md`。 第 27–28 页补充逐题评分、family 失分、判断变化和训练 token 账本。可编辑原稿在同一归档的 `results/posttraining/reports/sft-scheduling-retrospective-20261120.md`。

可在 VS Code 打开[样本](../../data/sft-five-goals-20261120/review-samples.json)、[训练集](../../data/sft-five-goals-20261120/train.jsonl)、[开发集](../../data/sft-five-goals-20261120/dev.jsonl)、[测试集](../../data/sft-five-goals-20261120/test.jsonl)、[采样批次](../../data/sft-five-goals-20261120/batch-plans.json)和[打分脚本](../../data/sft-five-goals-20261120/source/controlled_eval.py)。终点逐题输出见 [Baseline](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/baseline/test.json)、[Mixed](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/mixed/test.json)、[Interleaved](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/interleaved/test.json)、[正序分段](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/blocked_forward/test.json)和[倒序分段](../../weights/posttraining-408m/sft-five-goals-schedules-20261120/blocked_reverse/test.json)。

独立复盘 PDF 第 29 页记录 Lina 诊断。两版都给 Lina 通行证，只翻转培训记录的归属。既有共同起点、Mixed 和 Interleaved 仅做推理。可在 VS Code 打开[测试题](../../data/sft-five-goals-20261120/diagnostics/lina-induction-20261121/test.jsonl)、[评估入口](../../data/sft-five-goals-20261120/diagnostics/lina-induction-20261121/evaluate.py)和[逐题输出](../../data/sft-five-goals-20261120/diagnostics/lina-induction-20261121/outputs.json)。可编辑原稿位于后训练归档的 `results/posttraining/reports/lina-induction-retrospective-20261121.md`。

独立复盘 PDF 第 30 页记录两个必要条件的同模板对照。沿用原测试的 8 个场景，新增 64 个场景，分别翻转通行证和培训记录。可在 VS Code 打开[测试题](../../data/sft-five-goals-20261120/diagnostics/and-aligned-20261121/test.jsonl)、[评估入口](../../data/sft-five-goals-20261120/diagnostics/and-aligned-20261121/evaluate.py)和[逐题输出](../../data/sft-five-goals-20261120/diagnostics/and-aligned-20261121/outputs.json)。可编辑原稿在后训练归档的 `results/posttraining/reports/and-aligned-retrospective-20261121.md`。

独立复盘 PDF 第 31 页记录逻辑 100K 的启动。可编辑原稿在后训练归档的 `results/posttraining/reports/logic-100k-launch-20261121.md`。逻辑 100K 于 2026-11-21 启动，首支 Interleaved 从旧 6K 全量权重起步。每个逻辑场景含自然语言与形式版，共 80,000 条逻辑和 20,000 条旧技能练习，7,915,306 个监督 token。[训练数据](../../data/sft-logic-100k-20261121/train.jsonl) · [审阅样本](../../data/sft-logic-100k-20261121/review-samples.json) · [数据账本](../../data/sft-logic-100k-20261121/manifest.json) · [开发集](../../data/sft-logic-100k-20261121/dev.jsonl) · [测试集](../../data/sft-logic-100k-20261121/test.jsonl) · [评分](../../data/sft-logic-100k-20261121/source/score.py) · [跨设备训练入口](../../data/sft-logic-100k-20261121/source/train_portable.py) · [Mac 首支启动源码](../../data/sft-logic-100k-20261121/source/train.py) · [启动协议](../../weights/posttraining-408m/sft-logic-100k-20261121/launch.json) · [实时日志](../../weights/posttraining-408m/sft-logic-100k-20261121/train.log)。Mac 首支停于第 170 步。6000D 首支把每步 16 条样本分两次计算，停于第 655 步。配对计时支持每步一次算完 16 条，正式支按此设置从同一 A+6K 权重重跑，执行决定见复盘 PDF 第 32 页。[CUDA 逐步计时](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-benchmark.json) · [首支第 625 步开发集逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/dev-generation-0625.json) · [正式 CUDA 启动命令](../../data/sft-logic-100k-20261121/source/launch_cuda_microbatch16.sh) · [正式 CUDA 启动记录](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/launch.json) · [正式支学习率校准](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/lr-calibration.json)。

第 33 页记录逻辑 100K 的训练和开发集 loss、冻结测试，以及自然语言证明复核。[Loss 账本](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/loss-summary.json) · [最终逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/test.json) · [最终自然证明逐题复核](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/manual-proof-review-test-6250.json) · [第 1,500 步逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/development-best-test.json) · [第 1,500 步自然证明逐题复核](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/manual-proof-review-test-1500.json) · [权重归档回执](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/microbatch-16/archive_summary.json)。

第 34 页记录逻辑 100K 的 Mixed 启动。两组使用同一份数据和固定学习率 2e-5，每 10 步接触的样本完全相同。Mixed 已启动，固定比较第 1,500 和 6,250 步。[运行协议](../../data/sft-logic-100k-20261121/mixed-protocol.json) · [Mixed 批次](../../data/sft-logic-100k-20261121/batch-plan-mixed.json) · [启动回执](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/mixed/launch.json)。

第 35 页记录 100K 的 warmup 和余弦衰减对照。固定学习率 Mixed 归档后，远端依次运行两支。[Decay 协议](../../data/sft-logic-100k-20261121/cosine-protocol.json) · [启动时队列回执](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/cosine/queue.json)。

第 36 页记录固定学习率 Mixed 的完成结果及两种排程对照。[Mixed 终点逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/mixed/test.json) · [Mixed 第 1,500 步逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/mixed/test-step-1500.json) · [Mixed 最佳逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/mixed/development-best-test.json) · [终点自然证明逐题审阅](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/mixed/manual-proof-review-test-6250.json) · [权重归档](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/mixed/archive_summary.json)。

第 37 页记录两支余弦衰减完成后的配对比较。[Interleaved 逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/cosine/interleaved/test.json) · [Mixed 逐题输出](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/cosine/mixed/test.json) · [Interleaved 自然证明审核](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/cosine/interleaved/manual-proof-review-test-6250.json) · [Mixed 自然证明审核](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/cosine/mixed/manual-proof-review-test-6250.json) · [完成队列回执](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/cosine/queue.json) · [获选的本地终点权重备份](../../weights/posttraining-408m/sft-logic-100k-20261121-cuda/backups/manifest.json)。

| 实验 | 归档成员目录 | 训练次数 |
|---|---|---:|
| 6B base 指令诊断 | `instruction-baseline-20261118/` | 0 |
| 全参数英文 pilot | `english-sft-pilot-20261118/` | 1 |
| 全参数 SFT 学习率对照 | `sft-lr-screen-20261118/` | 3 |
| 短答案 SFT | `short-answer-sft-20261118/` | 1 |
| 16K 通用 SFT 与 8K 中途点 | `general-sft-16k-20261118/` | 1 |
| 100K 通用 SFT 与里程碑 | `general-sft-100k-20261118/` | 1 |
| 新题面上的四权重复评 | `paired-instruction-diagnostic-20261119/` | 0 |
| LoRA 起点与成对采样 | `lora-general-20261119/` | 4 |
| 单句式与八句式 | `lora-wording-20261119/` | 2 |
| 同一场景的多句式曝光 | `lora-paraphrase-20261119/` | 2 |
| 事实重述与可核验推导 | `lora-proof-20261119/` | 2 |
| 本机 MPS LoRA 新场景与新句式复评 | `corpus-a-mps-holdout-20261120/` | 0 |
| A 权重的 6K 英文 SFT 数据准备 | `sft-a-6k-20261120/` | 0 |
| A 权重的 6K MPS LoRA 与全量对照 | `corpus-a-sft-6k-mps/` | 2 |
| 6K 的 Yes/No 证据翻转与问句改写诊断 | `corpus-a-sft-6k-mps/logic-diagnostic/` | 0 |
| 从已有全量 SFT 继续的旧 6K 与改版 6K | `corpus-a-sft-data-ablation-20261120/` | 2 |
| 五项目标的混合、按批交错与分段对照 | `sft-five-goals-schedules-20261120/` | 4 |

6K 训练输入在本地 [train.jsonl](../../data/sft-a-6k-20261120/train.jsonl)，体积约 3.8 MB。来源、目标 token 数和 SHA-256 见 [manifest.json](../../data/sft-a-6k-20261120/manifest.json)，实选示例见 [samples.json](../../data/sft-a-6k-20261120/samples.json)。归档包含筛选脚本、清单和样本。

`closeout-20261119/` 保存实验索引、Mac 权重位置与哈希、AutoDL 清理回执及训练输入恢复映射。原始 6B base 与 8K 最佳权重分别登记在 [权重索引](../../weights/index.json)，复评继续使用原 tokenizer 和已留存的验证集。AutoDL 的精确训练输入归档位于 `/root/autodl-tmp/posttraining-archive-20261119/prepared-training-data.tar.gz`。

本机旧 Scaling 副本和试跑权重的逐文件核验、保留位置与清理回执，见 [provenance.records.zip](provenance.records.zip) 中的 `results/experiment_registry/local-storage-cleanup-20261121.json`。
