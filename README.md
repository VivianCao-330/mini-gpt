# mini-GPT

项目包含从手写 BPE 到 decoder-only GPT 的实现、一次 408M 参数 / 6B tokens 的 FineWeb-Edu 预训练，以及在 TinyStories 上完成的模型与训练对照。

| 持续更新的报告 | 主要问题 |
|---|---|
| [组件与训练配方](reports/ablations.md) | 架构、训练设置与执行方式的消融对照。 |
| [TinyStories Scaling Lab](reports/scaling_lab.md) | 在 TinyStories 上如何分配参数、tokens 和计算预算？ |
| [自定义实验](reports/innovative_experiments.md) | 随机可学习频率、quarter-cosine 和 QK 幅度门的收益能否复现？ |

GitHub 提供源码、测试、报告和图表。权重、语料、PDF 阅读版及逐次运行归档在本地工作副本保存。[实验归档目录](reports/results/README.md)

## 安装与运行

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

在已有 408M 权重和对应 tokenizer 的本地副本中，可运行下面的生成命令。

```sh
python -m inference.generate --checkpoint weights/pretraining-fineweb-edu-408m/6b-tokens/final.pt --tokenizer weights/pretraining-fineweb-edu-408m/tokenizer.pkl --prompt "The moon" --max-new-tokens 20
```
训练小模型可直接导入 `models.gpt.GPT` 并传入配置。408M 训练入口是 `python -m pretraining.train`，按 `eval_interval` 记录 validation CE。`python -m evaluation.periodic` 用显式指定的 run 和分片清单复评已保存的 checkpoint。`python -m evaluation.final` 可用独立 split 的 manifest 对选定权重做最终评分。各命令的参数见 `--help`。

### 一次运行经过哪些文件

下面以仓库根目录为工作目录。`python -m pretraining.train` 执行 [pretraining/train.py](pretraining/train.py) 的入口。该文件导入的模型、数据和优化器在同一个训练进程中被调用。`MANIFEST` 指向已准备好的分片清单，`RUN` 指向本次的新输出目录，`WEIGHT` 是选定权重，`TEST_MANIFEST` 要含独立 test split。仓库的预训练配置预算为 6B tokens，使用支持 BF16 的 CUDA 设备。

```sh
python -m pretraining.train --config pretraining/config.json --data "$MANIFEST" --output "$RUN"
tail -n 3 "$RUN/metrics.jsonl"
python -m evaluation.periodic --run-dir "$RUN" --manifest "$MANIFEST" --interval-tokens 500000000
python -m evaluation.final --checkpoint "$WEIGHT" --manifest "$TEST_MANIFEST" --split test --output "$RUN/eval/test.json"
```

周期复评默认把结果写到本次训练目录的 `eval/`，也可用 `--output` 改位置。加 `--once` 只检查一次，否则等待下一个达到 token 阈值的 checkpoint。

| 操作 | 程序内发生什么 | 可查看的输出 |
|---|---|---|
| 准备新语料 | `pretraining.prepare` 依次运行 `sample`、`tokenizer`、`encode` 三个阶段，各自接受 `--root`。手写 BPE 编码文档，`dataset/token_cache.py` 写分片。已有匹配的清单与分片时，训练直接读取。 | 数据根目录的 `tokens/manifest.json` 及 train、validation 分片 |
| 预训练 | `dataset/language_model_loader.py` 取输入和目标；`pretraining/model.py` 组装模型，`models/execution.py` 选择执行实现并调用 `kernels/attention.py`。训练入口通过 `engines/training.py` 累积梯度，通过 `engines/optimizers.py` 更新参数，再调用 `engines/checkpoints.py` 保存和归档。 | 终端每个 update 打印一行 JSON；输出目录保存 `metrics.jsonl`、`status.json`、checkpoint 和完成结果 |
| 生成 | `inference/generate.py` 读取权重和 tokenizer，将 prompt 编码，逐 token 前向、选择下一 token，最后解码。408M 入口使用 SDPA；temperature 为 0 时取最高分 token。 | 终端打印 prompt 和续写 |
| 对照实验 | 各条件用自己的配置和 run 目录；按协议用同一评价设置比较选定权重。切换 kernel 时，先对齐输出和梯度，再分别比较 kernel 耗时和完整训练步耗时。 | 每个条件的原始记录、配对结果和采用决定，按下文归档 |

### 后续代码放在哪里

- **GPU 架构与 kernel 工程**沿用 [kernels/](kernels/)。GPU 算子和对应的计时代码放在这里，模型选择 backend，组件正确性测试放在 [tests/components/](tests/components/)。当前 Triton attention 是待实现接口。接入 408M 时还需让预训练 backend 接受它，并处理该模型传入的未展开 GQA KV heads。
- **共享执行与优化器**在 [models/execution.py](models/execution.py) 和 [engines/optimizers.py](engines/optimizers.py)。前者保留现有专家合批、Attention 快速路径与 FFN 编译实现；后者统一单卡 Muon、AdamW 组合和可选 router 分组。CUDA Graph、排序分发和 grouped GEMM 尚未接入当前代码。
- **历史 RoPE 与组件实验**通过 [models/frequency_rope.py](models/frequency_rope.py) 构造；其专用 norm/bias 和频率参数配置不进入通用 GPT 或优化器。历史运行仍使用归档中的冻结源码。
- **Post-training** 的训练目标集中在 [posttraining/algorithms.py](posttraining/algorithms.py)。[posttraining/sft.py](posttraining/sft.py) 正在重写，集中处理问答读取、组批、训练调用和复评，训练循环复用 [engines/training.py](engines/training.py)。
- **分布式训练**在首次实现时新增 `distributed/`，供 pretraining 和 post-training 调用。它负责进程组、按 rank 分配数据、跨卡同步及多卡 checkpoint 的保存和恢复。当前预训练入口只支持单设备；接入时需保持全局 token 预算、各 rank 的数据游标和 checkpoint 写入一致。

## 数据与实验产物

- 早期 TinyStories 实验在本地保留验证 token、tokenizer 与 [数据清单](data/tinystories-legacy-provenance.json)。训练 token 和原文 JSONL 已清理。408M 正式预训练使用 FineWeb-Edu。
- 408M 的 FineWeb-Edu 验证分片、原始清单和数据来源记录已备份到本地 `data/fineweb-edu-408m/`。复评时使用 `--manifest data/fineweb-edu-408m/tokens/manifest.json --split validation`。2026-11-19 已从 AutoDL 清理 FineWeb-Edu 的训练分片和 tokenizer 训练文本。远端保留原 tokenizer、验证分片及原始清单，继续预训练前需要重新准备训练分片。[预训练记录](reports/results/README.md)（本地归档 `pretraining_408m.records.zip`）
- 408M 后训练已暂停。Mac 留存 8K 最佳权重、10 份 LoRA adapter、小型固定复评题、指标与逐题输出。AutoDL 续存 final / best 权重，并用一份校验过的压缩包保留实际训练输入。加载路径、匹配的起点与 tokenizer 见 [权重索引](weights/index.json)。[实验与归档索引](reports/results/README.md#408m-后训练)

- `python -m pretraining.prepare` 准备 FineWeb-Edu 语料。[`dataset/token_cache.py`](dataset/token_cache.py) 写入 uint16 分片并记录哈希；[`dataset/language_model_loader.py`](dataset/language_model_loader.py) 从内存或分片取训练窗口，返回输入 `[a, b, c]` 和对应目标 `[b, c, d]`。语料文件放在 `data/`。
- 模型权重按 `weights/<研究>/<run>/` 保存。生成命令按权重索引（本地 `weights/index.json`）选模型和 tokenizer。逐次实验配置、指标和冻结源码见[原始结果索引](reports/results/README.md)。
- 更新上表中的 Markdown 后，运行 `python reports/render.py` 生成 PDF。默认字体来自 macOS。

## 实验怎么记

一个研究问题对应一份证据归档，一个实际训练的配置和 seed 对应一个 run。同一 checkpoint 上的复评、生成、计时或干预都挂在原 run 下，注明 checkpoint 和设置。中断后原样续训沿用 run ID；从同一点改配方继续训练，另记分支 ID、共同起点和改动。

新 run 在已有运行记录或研究协议中写明执行机器、工作目录，以及实际启动、续训和最终评分的命令；同组运行可以共用一条命令模板并列出每个 run 的真实参数。记录影响结果的环境设置，省略密钥和日常查看日志的命令。

| 什么时候 | 记在哪里 | 最少记什么 |
|---|---|---|
| 开跑前 | 研究协议，同组 runs 共用一份，最终随研究归档 | 问题、对照组、唯一预期变化或共同改变的配方、固定条件、训练预算、seeds、开发集选择规则、主指标与实际 split。速度实验另记硬件、精度、计时范围、预热和重复次数。 |
| 训练中 | 每个 run 自己的输出目录，预训练用 `--output` 指定 | run ID、smoke / pilot / 正式、实际配置、代码版本或源码哈希、数据 manifest 与 tokenizer 身份、起始权重。保留有 step 和累计 tokens 的训练曲线、各组 LR、周期 validation 及中断位置。 |
| 收尾 | `reports/results/<研究>.records.zip`；入口见 [reports/results/README.md](reports/results/README.md) | 每个 run 的状态、实际预算、逐 seed 指标、选中了哪个 step 及理由。最终评分记录 split、评估 token 数或样本数、checkpoint 身份和评估设置。有独立 test 时在选定模型后评分；只有 validation 时就报告 validation。负结果、OOM 和中止条件保留能解释决定的记录。 |
| 存权重 | `weights/<研究>/<run>/`，登记在 weights/index.json（本地 `weights/index.json`） | 默认留 best 或 last 一份，以及加载所需的配置、tokenizer 和哈希。两份各有明确用途时才同时保留，并记录原因。其他评估点的步数、指标和输出留在证据归档。仅在远端时写明远端路径与核验状态。完整续训状态按下方保留规则处理。 |
| 写结论 | 更新对应报告和实验归档 | 组件与训练配方进 ablations，TinyStories 规模与预算进 scaling_lab，自定义频率 RoPE、quarter-cosine 等进 innovative_experiments。408M 生产预训练与 Base 对照沿用其证据归档。SFT 详录放在本地独立复盘 PDF，原稿与证据随 408M 后训练归档保存。 |

`pretraining.train` 会在输出目录写实际配置、训练指标、周期 validation、完成结果，并在正常完成时调用权重归档器。独立 test、研究归档打包、更新结果目录和权重索引、写报告都要另行完成。更新证据包时保留旧成员，校验新增成员的大小和 SHA-256，更新包内 `CONTENTS.json`；新增归档或变更历史别名时同步更新 catalog.json（本地 `reports/results/catalog.json`），核对包内可读后再清理工作副本。

**可以省掉什么？** 共用语料、tokenizer 和相同权重各存一份，其他位置引用路径与哈希。已完整写入指标的重复终端输出、可由留存数据和代码重画且未被报告引用的临时图、普通 smoke 的逐步调试打印，都可以省掉。smoke 留下配置、通过或失败和关键报错即可。备份不计入 run 数；多个 seed 的原始结果、未采用的对照和选模依据均要保留。

## Experiment defaults

新质量、组件与数据研究以 Muon + AdamW 为起点，分组 LR 的 AdamW 为强对照。内部矩阵用 Muon，embedding、输出头及 norm 用 AdamW。冻结各组学习率、衰减、裁剪、精度、更新预算、评价分区与 seed。换规模或数据时先在 development 上校准 LR，正式阶段执行既定协议。历史 medium/4C0 的 Muon 0.024、辅助 AdamW 0.009 只对应当时的训练设置。[优化器对照](reports/scaling_lab.md)

## Checkpoint retention

正在训练或中断时保留一份可完整恢复的 rolling latest（包括模型、优化器、调度、RNG 与数据游标）。完成的 run 默认归档一份模型权重及匹配的配置、tokenizer 和源码身份。按开发集选定模型的 run 留 best，固定终点对照或没有开发集选模的 run 留 last。仅在两份权重都有独立用途时同时留存，并记录用途。同一份权重兼作 best 和 last 时只保存一份，两个角色均登记。其他评估点留存步数、结果和逐题输出。明确续训或做 exact-resume 验证时，可在 run 内的 `checkpoint_retention.json` 指定 `keep_full_state`、`reason` 和 `release_when`。本次 LR A/B 的两份完整 endpoint 保存在原服务器，本地保留推理权重。

开跑前分别预算远端和本地的峰值、归档后占用及原子写入所需的余量。新 run 要写带完成状态和步数预算的 manifest 或 result。归档须等训练与最终评估完成，核对预期 run 数、拟保留检查点的步数和对应结果，重新加载并逐项比较参数、buffers 与保留元数据，严格加载对应模型并比较固定输入输出。哈希和恢复映射核验完成后才释放旧状态；遇到未完成、未识别或核验失败的文件，保留原件与错误记录。

`pretraining.train` 在完成时直接调用归档器。对其他前台训练程序可用下列入口。自定义模型通过 `--factory 模块名:函数名` 或 `--factory 文件路径:函数名` 提供匹配的验证工厂。预训练归档可用 `--factory pretraining.model:archive_factory` 单独重试。命令中的尖括号表示要替换的参数。

```text
python -m engines.checkpoints --results-root <run-root> --expected-runs <N> -- <foreground training command>
python -m engines.checkpoints archive --results-root <run-root> --expected-runs <N>
```

第二条命令可在训练成功而归档失败时单独重试。以 `checkpoint_archives.json` 核对当前存储形式和 SHA-256，以 `archive_summary.json` 核对完成情况。完整恢复前调用 `require_resumable`。推理归档用于生成与评估。历史冻结源与负结果随相应研究记录保留。
