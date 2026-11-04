# mini-gpt

A small, from-scratch decoder-only Transformer trained on TinyStories, with a byte-level BPE tokenizer and reproducible controlled ablations. The original baseline architecture is 8 layers, width 384, 6 heads, FFN width 1536, RMSNorm, RoPE, ReLU, and an untied language-model head; **14,571,648 parameters**.

The original 3000-step baseline and its CSV are preserved. Fresh controlled runs separately test RoPE-off, GELU, and zero weight decay against a fresh baseline. Read [actual results](docs/results.md), [technical note](docs/technical-note.md), and [architecture](docs/architecture.png).

## Setup

```sh
git clone https://github.com/VivianCao-330/mini-gpt.git
cd mini-gpt
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Tested with Python 3.13.15 and the exact package versions in requirements.txt on macOS ARM64, CPU, four threads. PyTorch accelerator availability depends on the host. The trainer chooses CUDA, then MPS, then CPU with `--device auto`; explicitly select `--device cpu` to match these runs. Strict deterministic mode may reject unsupported accelerator operations; use CPU in that case. Numerical results need not match across PyTorch versions or devices.

## Data and tokenizer

```sh
python prepare_data.py
python build_tokens.py
python verify_data.py
```

The downloader pins TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`, streams in dataset order, and saves the first 10,000 nonempty training stories and 1,000 validation stories as JSONL. The tokenizer learns up to 256 BPE merges from the first 200 training stories, using regex pretokens over UTF-8 bytes. The 512 base/merged tokens plus EOS ID 512 make vocabulary size 513. EOS is appended after each story; tensors concatenate stories, so windows may cross boundaries. No validation text trains BPE. The recorded tensors contain 3,736,309 training and 335,543 validation tokens.

Raw data, tokens, pickle tokenizer, and checkpoints are intentionally excluded from git. Rebuild them locally. `data/provenance.json` records the original file hashes. `verify_data.py` exits nonzero on mismatches; investigate them before claiming matched reproduction. The historical downloader did not record revision, so the cached revision is evidence rather than proof of historical provenance. Serialization hashes can change across versions. Downloader/tokenizer refuse to overwrite existing artifacts; use a separate clean clone to rebuild. Only load pickle/tokenizer and checkpoint files you trust.

## Train a matched experiment suite

```sh
python experiments.py --variant all --seed 42 --steps 3000 \
  --eval-interval 250 --eval-batches 20 --device cpu --threads 4 \
  --output results/reproduction_seed42
```

`train_real.py` forwards to the same safe CLI. Each variant gets its own directory, CSV, manifest, and final checkpoint. Existing directories cause an error rather than overwrite or resume. Use a new output directory for every rerun. The committed `results/controlled/` directories already contain published logs, so the command above chooses a different root. To run only one treatment:

```sh
python experiments.py --variant rope_off --output results/new_rope_off
python experiments.py --variant gelu --output results/new_gelu
python experiments.py --variant no_weight_decay --output results/new_no_decay
```

Run matching controls with identical seed/data/steps when changing these settings. Shared defaults: AdamW lr 0.0003, decay 0.01, batch 4, context 128, 3000 updates, evaluation every 250 updates plus step 1, 20 fixed validation batches. Treatment changes only its named setting. Seed 42 controls initialization; independent generators 43 and 44 control training and validation sampling. Validation resets to the same windows at each evaluation; evaluation never changes training order. No dropout or stochastic model layers are used.

Checkpoints are written after the final update and contain model, optimizer, configuration, step, global CPU RNG, and training-sampler RNG. Automatic resume is deliberately unsupported in the controlled runner. Interrupted runs are incomplete and must be rerun under a new root. The manifest has status `completed` only after checkpoint writing. `train_legacy.py` is historical source retained for audit; it uses old resume behavior and should not be used for controlled comparisons.

## Generation

After training/rebuilding the tokenizer:

```sh
python sample_text.py \
  --checkpoint results/reproduction_seed42/baseline_control_seed42/checkpoint.pt \
  --prompt 'Once upon a time' --seed 42 --max-new-tokens 100 --device cpu
```

To sample the preserved historical baseline locally, select `--checkpoint checkpoints/baseline.pt`. Checkpoints are not supplied in a fresh Git clone. Generation samples from softmax with temperature 1, no top-k/top-p filtering, crops context to 128 tokens, and stops immediately when EOS is sampled. For generated incomplete UTF-8 sequences, display uses replacement characters. Changing the seed changes sampled text. Low loss alone does not establish coherent stories.

## Verification and plots

```sh
python -m unittest discover -s tests -v
python experiments.py --tiny --steps 2 --eval-batches 1 --output results/verification_new
python verify_experiments.py --results-root results/reproduction_seed42
python plot_results.py --logs-only
python draw_architecture.py
```

`verify_experiments.py` recomputes final validation losses from local training checkpoints and compares them with CSVs. The preserved historical checkpoint is checked when available locally. `plot_results.py --logs-only` renders the committed published logs without requiring excluded checkpoints.

The tests verify causal attention, RoPE norm preservation, finite gradients, matching initial weights across treatments, repeatable batch selection, and immediate EOS termination. Tiny runs are smoke tests, never experimental evidence. `tests/test_tokenizer.py` creates a disposable ignored local pickle. Historical `train_smoke.py` and the standalone `generate.py` demo target an old smoke checkpoint and are not required by this workflow.

`plot_results.py` reads the preserved CSV plus the formal `results/controlled/*/loss.csv`, checks completed manifests, checkpoint hashes, step counts, parameter counts and matching data/source fingerprints, and writes PNG/SVG plots, `results/summary.csv`, and `docs/results.md`. To rerender without local checkpoints, use `--logs-only`; that explicitly skips checkpoint verification. Default verification requires the ignored local final checkpoints. No fabricated or interpolated loss records are added.

## Files

- `model.py`: custom attention, adjacent-pair RoPE, RMSNorm, FFN, decoder.
- `tokenizer.py`, `prepare_data.py`, `build_tokens.py`, `batches.py`: data path.
- `experiments.py`, `train_real.py`: safe fresh-run controls.
- `sample_text.py`, `generate.py`: checkpoint sampling and EOS-aware loop.
- `results/baseline.csv`: immutable historical logs; `results/controlled/`: formal paired runs.
- `data/provenance.json`: original baseline/data hashes; per-run manifests: source/data/config metadata.
- `docs/`: plots, architecture source/image, technical note, experiment report, verification record.

Token data, checkpoint weights, credentials, and environments are excluded. Reports, logs, source snapshots, and bounded diagnostic arrays are included for inspection. Smoke and pilot results are labeled by their directory names and are not formal comparison evidence. Sources are educational research code; dataset terms remain those of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).


## Extended models and experiments

The baseline above remains the historical reference; optional configurations have different parameter counts and training budgets.

- `model.py`: configurable QK normalization, GQA, sliding-window attention, position-aware KV caching, tied embeddings, MoE, MTP, and component variants.
- `modern_model.py`: independent implementation with RMSNorm, QK normalization before RoPE, SwiGLU, full causal attention, and KV caching; optional GQA, tying, MoE, and MTP. It does not import `model.py`. `modern.model.py` is a compatibility entry point.
- `*_experiments.py`, `*_ablation.py`, `moe_study.py`, and `kv_cache_study.py`: controlled component studies. Consult each runner's `--help` for its own settings; do not assume the baseline budget applies to every suite.
- `research/rope_study/`: isolated RoPE study, frozen training snapshots, corpus preparation, confirmation evaluation, and retrieval diagnostics. See its [workspace notes](research/rope_study/README.txt). Corpus and checkpoints must be supplied locally; historical manifests retain the original machine paths for provenance.
- `tests/`: model, cache, generation, and experiment checks. Run `python -m unittest discover -s tests -v`. The VS Code configuration uses the same test directory.

Research tests use their own working directory and local corpus fixtures:

```sh
cd research/rope_study
../../.venv/bin/python -m unittest discover -s . -p 'test_*.py'
```

The corpus sampler tests require `corpus_build_smoke/`, which is excluded from Git. A fresh clone must prepare that fixture before running those integration checks.

## Experiment reports

| Study | Results |
| --- | --- |
| Original controlled baseline and FFN comparisons | [Results](docs/results.md) |
| MTP baseline / combined comparison | [Report](results/mtp_combined_20261102_seed42/report.html) |
| Bias, learnable RoPE, LayerNorm (MPS) | [Report](results/components_mps_20261102_seed42/report.html) |
| Interrupted CPU component suite (partial) | [Report](results/components_20261102_seed42/report.html) |
| RoPE long training, three paired seeds | [Report](results/rope_long_mps_20261102/report.html) |
| RoPE initialization comparison | [Report](results/rope_random_mps_20261102/report.html) |
| RoPE Week 4, 26 training experiments | [Markdown report](results/rope_week4_20261104/REPORT.md) · [Index](results/rope_week4_20261104/index.html) · [Attribution CSV](results/rope_week4_20261104/attribution.csv) |
| Generated-text review | [Review](results/rope_week4_20261104/TEXT_REVIEW.md) |
| Attention-distance diagnostic | [Supplement](results/rope_week4_20261104/attention_distance_20261104/REPORT_ADDENDUM.md) |
| Single-fact retrieval versus distance | [English report](results/rope_week4_20261104/single_fact_distance_20261104/REPORT.md) |

GitHub displays HTML files as source; download/open them locally for their rendered layout. Markdown reports can be read directly on GitHub. Protocols, CSVs, verification records, and source snapshots accompany the reports. Retrospectively added metadata is labeled as such; interrupted runs and smoke/pilot runs should not be pooled with completed formal comparisons.

### What the retrieval experiment supports

Nine existing final checkpoints (three recipes, seeds 43–45; training context 512) all passed a balanced single-fact continuation test at short distance: 16/16 each. Mean four-choice accuracy after inserting neutral filler was:

| Filler tokens | Fixed RoPE | Shared-log learned RoPE | Random layer-specific learned RoPE |
| --- | ---: | ---: | ---: |
| 0 | 100% | 100% | 100% |
| 512 | 55.73% | 83.85% | 86.98% |
| 1,024 | 26.56% | 30.73% | 51.56% |
| 2,048 | 25.00% | 24.48% | 26.56% |

Chance is 25%. The random recipe improved over fixed RoPE in all three seeds at 512 and two of three at 1,024; variability was substantial and performance approached chance at 2,048. This supports a limited, task-specific retrieval benefit for the **complete recipe**, not a causal attribution to frequency learning alone or proof that it preserves correct attention-key rankings. Candidate likelihood ranking is not free generation. The earlier multi-fact probe failed even nearby and cannot establish a positional failure mechanism. See the English report for controls, per-seed values, and reproduction commands.

Existing checkpoint weights and datasets are not distributed with this repository. Paths in archived manifests document the original execution environment, rather than portable download locations. Reproducing diagnostics requires the corresponding local artifacts; published tables and plots remain inspectable without them.
