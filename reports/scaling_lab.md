# TinyStories Scaling Lab

在 TinyStories 上比较模型大小、训练计算量和数据池大小。

更新于 2026 年 11 月 19 日。

## 主要发现与决策

| 主题 | 实验证据与主要发现 | 因此做出的决策 |
|---|---|---|
| 计算预算 | C0 和 2C0 时 5.77M 最好，4C0 时 11.15M 最好。 | 按预算选模型和训练 token 数。 |
| 优化器 | 54 次确认训练中，Muon + AdamW 在和分组 AdamW 的 18 对比较中均得到更低 test NLL。 | 质量实验以 Muon + AdamW 为基线，保留分组 AdamW 对照。 |
| 训练数据 | 同样处理 15.36M tokens，Muon 在 1M / 4M / 16M 池的 development NLL 为 2.28916 / 1.32715 / 1.24314。 | 优先缓解小数据池反复采样造成的过拟合。 |

> **尚未解决的问题。** 扩大 TinyStories 的模型尺寸和计算预算后，最优参数量与训练 token 数会怎样变化？

## 1. 参数量 × 训练计算预算

**问题。** 相同训练计算量下，应该训练更大的模型还是让较小模型看到更多 tokens？

**设置。** ModernGPT 5.77M、11.15M、19.28M；矩阵运算预算 C0=1.2×10^15、2C0、4C0 FLOPs；每批 64 条序列，上下文 256；5% warmup + cosine。AdamW、split AdamW、Muon+AdamW 分别调 LR。用种子 42 在 development 上选配方，再用种子 43 和 44 确认。搜索阶段有 595 次训练，确认阶段有 54 次。

| 预算 | 本次 development frontier | Dev NLL | 对应确认 test NLL 均值 |
|---|---|---:|---:|
| C0 | small + Muon | 1.52895 | 1.53611 |
| 2C0 | small + Muon | 1.43560 | 1.44217 |
| 4C0 | medium + Muon | 1.35419 | 1.36282 |

在 4C0 预算下，medium + Muon 的内部矩阵学习率为 0.024，辅助组为 0.009。训练 4,140 步，处理约 67.83M tokens。

![模型尺寸与验证 loss](figures/compute-frontier.png)

**解释。** 当前三个尺寸和三档预算下，最优模型大小随预算改变。这是测得的 frontier；数据、tokenizer、架构、搜索范围共同限定结论。矩阵 FLOPs 不包含全部优化器与系统开销。共享 GPU 的进程耗时不能当独占吞吐。

[一页结论与完整 lab](results/README.md)（本地归档 `scaling_optimizers.records.zip`）

## 2. 优化器控制：分组 LR 是否解释 Muon 优势？

**改动。** 给 AdamW 的内部矩阵与辅助参数独立 LR 搜索，和单 LR AdamW、Muon+AdamW 比较。

**结果。** split AdamW 在 18/18 配对 seed 上降低 test NLL，缩小原先与 Muon 差距约 17–52%；Muon 相对 split AdamW 仍 18/18 更低。续写选择题 Muon 为 17 胜 1 负，但 medium/4C0 仅 83.20% 对 83.01%，任务差异很小。

**决策。** 后续保留 split AdamW 强控制；不把“优于单 LR AdamW”的全部收益直接归因于正交化。达到相同 dev NLL 的独占时间比较仍需单独测量。

[完整矩阵分析与先导与后续验证](results/README.md)（本地归档 `scaling_optimizers.records.zip`）

<!-- page -->

## 3. 数据池大小：固定训练预算

**设置。** ModernGPT 约 14.56M，1M/4M/16M 池，三个配对种子；每次训练 30,000 步，处理 15.36M tokens。Muon 和辅助 AdamW 的学习率分别为 0.008 和 0.0003。LR 在 4M 池选择，未逐池单独调参。

| 数据池 | 完整 development NLL | Confirmation NLL |
|---|---:|---:|
| 1M | 2.289163 | 2.647384 |
| 4M | 1.327148 | 1.545362 |
| 16M | 1.243139 | 1.439786 |

![数据量学习曲线](figures/data-pool.png)

在 AdamW 的九次正式训练中，4M 相对 1M 的平均 development NLL 差为 −1.12865，16M 相对 4M 为 −0.06955。换用 Muon 后先做 24 次 LR 校准，再做九次正式训练。两套配方都观察到扩大数据池能改善终点。

**解释。** 1M 池中期 dev loss 见底后回升；更大数据池在相同 processed tokens 下减少重复暴露。replacement sampling 的 processed tokens 不等于独立覆盖。曲线使用 sampled development，表格使用完整分区，两者数值口径不同。

[Muon 数据量研究与此前 AdamW 配方对照](results/README.md)（本地归档 `data_pool.records.zip`）
