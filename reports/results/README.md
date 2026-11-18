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
| 408M 预训练、分支选择、执行对照及诊断 | `pretraining_408m.records.zip` |
| 408M 指令与论证分析的后训练基线 | `posttraining_408m.records.zip` |
| bAbI 单事实地点追踪与生成 | `capabilities.records.zip` |
| 历史登记、恢复映射、存储核验及回归记录 | `provenance.records.zip` |

归档位置与历史路径别名（`catalog.json`） · 权重位置及加载配置（`../../weights/index.json`） · 语料成员与哈希（`../../data/corpora.json`）

新证据更新所属归档和对应的长期报告。查看原始数据可直接读取 ZIP 成员，无需解压整套实验。
