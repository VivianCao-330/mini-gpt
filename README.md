# mini-GPT

我用 PyTorch 从头写了一个 decoder-only GPT，从字节级 BPE 分词开始，最初用 TinyStories 训练小模型，后来用同一套 Transformer 组件搭了一个 408M 参数的模型，在 FineWeb-Edu 上训练了 6B 个 token。

[后训练](#后训练)部分实现了监督微调、偏好优化、强化学习和模型蒸馏。以同一道题为例，SFT 让模型学习示范答案，DPO 给它一对有偏好顺序的答案，GRPO 则让模型自己答几次，再比较这些回答的得分。

想看模型本身，可以从 [GPT.forward](models/gpt.py) 开始。想看一次参数更新怎么完成，可以直接读 [训练循环](engines/training.py) 和 [Muon、AdamW 的参数分组](engines/optimizers.py)。

## 在 CPU 上跑一次前向传播

在仓库根目录用 Python 3.11 或更高版本安装依赖。

```sh
python -m pip install -e .
```

下面用一句话训练一个小词表，把同一句话编码后交给随机初始化的两层 GPT。这个例子只需要 CPU 和上面安装的依赖。

```python
import torch
from engines.losses import main_loss_from_logits
from models.gpt import GPT
from tokenization.tokenizer import encode, train_bpe

text = "The cat sat on the mat."
merges = train_bpe(text, vocab_size=264)
tokens = torch.tensor([encode(text, merges)])
inputs, targets = tokens[:, :-1], tokens[:, 1:]

model = GPT(vocab_size=256 + len(merges), d_model=64, n_heads=4, d_ff=128, n_layers=2)
logits = model(inputs)
loss = main_loss_from_logits(logits, targets)

print(inputs.tolist(), targets.tolist())
print(logits.shape, loss.item())
```

看第一行输出，目标序列比输入往后错了一位。假设分词后得到 `[a, b, c, d]`，模型读到 `a, b` 时就要预测 `c`。第二行的 `logits` 形状是 `[batch 大小, 输入长度, 词表大小]`，最后一维给出每个候选 token 的分数。重新运行时，初始权重会变，loss 也会跟着变。

## 代码从哪里读起

| 环节 | 入口 | 实现 |
| --- | --- | --- |
| 分词与组批 | [tokenizer.py](tokenization/tokenizer.py) · [language_model_loader.py](dataset/language_model_loader.py) | 从 256 个字节值开始学习 BPE 合并规则，从 token 序列中抽取训练窗口。 |
| Transformer | [gpt.py](models/gpt.py) · [attention.py](kernels/attention.py) | 在 Q 和 K 上应用 RoPE，支持 GQA、滑动窗口和 KV cache。前馈层可以选 dense 或 MoE。 |
| 预训练 | [model.py](pretraining/model.py) · [train.py](pretraining/train.py) | 408M 模型交替使用 dense 和 MoE 层。每个 MoE 层为每个 token 从 4 个专家中选 2 个。 |
| 参数更新 | [training.py](engines/training.py) · [optimizers.py](engines/optimizers.py) | 累积多个小批次的梯度。预训练用 Muon 更新块内的主要权重矩阵，AdamW 更新词嵌入、输出层、归一化参数和路由器。 |
| 后训练 | [sft.py](posttraining/sft.py) · [posttrainer.py](posttraining/posttrainer.py) · [algorithms.py](posttraining/algorithms.py) | 训练器负责组批、生成回答和调用评分函数，各算法分别计算训练目标。 |
| 评估与生成 | [periodic.py](evaluation/periodic.py) · [final.py](evaluation/final.py) · [generate.py](inference/generate.py) | 在训练期间复评检查点，选定权重后对指定分区评分，或从提示词开始逐个生成 token。 |

## 后训练

| 手里有什么 | 方法与代码入口 | 一次更新用到什么信息 |
| --- | --- | --- |
| 问题和示范答案 | [SFT](posttraining/sft.py) | 从 JSONL 读取 `question` 和 `answer`，只对答案和结束符计算损失。累积梯度时按有效目标 token 数给小批次加权。 |
| 同一问题的两份答案，已标出偏好 | [DPOTrainer](posttraining/posttrainer.py#L45) | 对比当前模型和冻结的参考模型分别给两份答案的打分，提高偏好答案的相对概率。 |
| 提示词和奖励函数 | [GRPO](posttraining/posttrainer.py#L135) · [Dr. GRPO](posttraining/posttrainer.py#L174) · [SAPO](posttraining/posttrainer.py#L182) · [RLOO](posttraining/posttrainer.py#L194) | 每道题采样多份回答，用同组回答的奖励作比较。各方法计算相对得分或调整更新幅度的方式不同。 |
| 提示词、奖励函数和带价值头的模型 | [PPOTrainer](posttraining/posttrainer.py#L235) | 价值头估计从每个位置继续生成能得到多少回报。训练器结合实际奖励和估计值，更新策略与价值头。 |
| 提示词和教师模型 | [On-policy distillation（OPD）](posttraining/posttrainer.py#L213) | 学生先生成回答，教师和学生再沿着这份回答逐个位置预测下一个 token，比较两者在整个词表上的概率分布。 |

如果只想训练少量参数，可以在创建优化器前调用 [`attach_attention_lora`](posttraining/algorithms.py#L44)。它冻结原模型，在每层 attention 的 `W_q` 和 `W_v` 上加可训练的低秩矩阵。生成时用 `--adapter` 加载与基础权重配套的 LoRA 适配器。

## 用已有权重续写

准备好模型检查点和训练时配套的分词器，把下面的路径换成自己的文件。仓库只提供代码和配置，语料、训练权重和运行记录由使用者在本地准备。

```sh
python -m inference.generate --checkpoint path/to/model.pt --tokenizer path/to/tokenizer.pkl \
  --prompt "The moon" --max-new-tokens 20 --temperature 0
```

`--temperature 0` 每一步都选分数最高的 token。支持 KV cache 的 GPT 模型可以加 `--use-cache`，复用前面各个位置已经算好的 K 和 V。

## 408M 单卡预训练

[默认配置](pretraining/config.json) 使用支持 BF16 的 CUDA 设备，上下文长度为 1,024，每次更新处理 65,536 个 token，训练预算为 6B 个 token。

[数据准备脚本](pretraining/prepare.py) 依次执行 `sample`、`tokenizer`、`encode`。三个阶段共用一个 `--root`，最终在其下生成 `tokens/manifest.json` 和对应的数据分片。已有完整的训练和验证分片时，可以直接指定清单和一个新的输出目录。

```sh
python -m pretraining.train --config pretraining/config.json \
  --data data/fineweb-edu/tokens/manifest.json --output weights/run-01
```

每步指标写入 `metrics.jsonl`。中断后，用相同的配置、数据和输出目录加上 `--resume` 继续训练。训练正常结束后，程序会验证并归档权重。

<details>
<summary>训练记录、默认设置与检查点保留规则</summary>

## 实验怎么记

每次训练记录配置、种子、数据清单、分词器、初始权重、代码版本、运行环境和启动命令。开始前确定训练预算、对照条件、开发集选模规则和最终评分分区。中断后原样续训沿用同一运行编号，改变配方后从同一点继续则另记分支和共同起点。

训练时记录步数、累计 token 数、每组学习率、验证结果和中断位置。收尾时按种子保存实际预算、候选检查点、选中理由和最终分数，包括失败或提前停止的运行。选定模型后再用独立测试集。只有验证集时，明确报告验证结果。

## Experiment defaults

新模型先在开发集上分别校准 Muon 和 AdamW 的学习率。做纯 AdamW 对照时，给相同的两组参数分别调学习率。正式比较前固定学习率曲线、梯度裁剪、精度、预算、评分分区和种子。复现实验沿用原协议。

## Checkpoint retention

正在训练或中断待恢复时，滚动保存一份包含优化器、学习率进度、随机数状态和数据位置的完整检查点。完成后默认保留一份模型权重和元数据。按开发集选模时保留 best，比较固定终点时保留 last。两者各有用途时记录原因，同一步只存一份。

开跑前估算本地和远端的峰值及最终占用。计划续训或验证精确恢复时，在 `checkpoint_retention.json` 中写明 `keep_full_state`、`reason` 和 `release_when`。其余运行保留各评估点的步数、分数与输出。

[预训练入口](pretraining/train.py) 会调用 [归档器](engines/checkpoints.py)。其他前台训练程序可用第一条命令启动，归档失败后用第二条单独重试。将 `<run-root>`、`<N>` 和 `<command>` 分别换成输出根目录、预计完成的运行数和前台训练命令。

```text
python -m engines.checkpoints --results-root <run-root> --expected-runs <N> -- <command>
python -m engines.checkpoints archive --results-root <run-root> --expected-runs <N>
```

每次运行结束时，在 `manifest.json` 或 `result.json` 中写入 `status: completed` 和 `config.steps` 或 `config.max_steps`。等所有训练进程和最终评估结束，再核对运行数、选中步数和对应结果。自定义模型用 `--factory` 指定匹配的构造函数，408M 模型用 `--factory pretraining.model:archive_factory`。

释放完整状态前，严格重新加载模型，核对参数、缓冲区、元数据、固定输入的输出、文件哈希和恢复路径。遇到失败时保留原件，检查 `managed_execution.json` 和 `archive_summary.json`。用 `checkpoint_archives.json` 核对归档形式及 SHA-256，精确续训前用 `require_resumable` 检查完整状态。

</details>
