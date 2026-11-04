# KV cache experiment

## Setup

CPU, float32, batch 1, 4 PyTorch threads. Randomly initialized GPT: 4 layers, d_model 128, 4 query heads, FFN 512, vocabulary 513. MHA has 4 KV heads; GQA has 2. Same seed and model weights across modes within each configuration; MHA and GQA have different K/V shapes and cannot have identical complete weight tensors. Prompts are identical across modes and head configurations. Greedy decoding; 3 timed repeats after warmup; independent processes. No EOS.

Sliding-window attention uses W=32 and has different semantics from full-history attention. Each cached mode is compared to its own uncached full-sequence reference, including all layers. Equality of greedy token sequences is checked for every benchmark. 24 numerical tests cover chunked prefill/decode, MHA/GQA, RoPE on/off, QK norm on/off, and full/1/8 token attention windows; cache positions and bounds are checked.

## Measurements

Each cell is median total milliseconds / decode tokens per second / peak process RSS MiB / maximum retained KV KiB. Decode time includes selecting all generated tokens and the forward passes for all but the last; end-to-end includes prefill. RSS is process high-water mark including runtime, model and warmup; it is not incremental cache memory and should not be subtracted to infer small memory differences. KV size counts tensor elements retained between calls, not temporary attention buffers or allocator storage.

| KV heads | Prompt | New | Full recompute | Full cache | Sliding reference | Bounded cache |
|---:|---:|---:|---|---|---|---|
| 4 | 32 | 16 | 11.96 / 1417 / 206.6 / 0.0 | 7.33 / 2407 / 206.5 / 188.0 | 12.08 / 1403 / 206.8 / 0.0 | 7.79 / 2269 / 205.4 / 124.0 |
| 4 | 32 | 64 | 59.97 / 1079 / 207.4 / 0.0 | 28.34 / 2317 / 208.2 / 380.0 | 60.61 / 1069 / 207.3 / 0.0 | 30.10 / 2179 / 206.0 / 124.0 |
| 4 | 128 | 16 | 27.30 / 617 / 207.4 / 0.0 | 9.62 / 2002 / 206.7 / 572.0 | 26.77 / 631 / 207.7 / 0.0 | 8.51 / 2294 / 206.9 / 124.0 |
| 4 | 128 | 64 | 117.51 / 551 / 208.6 / 0.0 | 34.81 / 1922 / 206.8 / 764.0 | 118.78 / 545 / 208.8 / 0.0 | 30.63 / 2201 / 206.3 / 124.0 |
| 2 | 32 | 16 | 11.47 / 1479 / 206.6 / 0.0 | 7.38 / 2402 / 205.6 / 94.0 | 11.74 / 1444 / 206.5 / 0.0 | 7.67 / 2318 / 205.2 / 62.0 |
| 2 | 32 | 64 | 57.39 / 1128 / 207.0 / 0.0 | 28.78 / 2277 / 207.2 / 190.0 | 59.13 / 1095 / 207.7 / 0.0 | 29.64 / 2211 / 206.0 / 62.0 |
| 2 | 128 | 16 | 26.30 / 643 / 207.2 / 0.0 | 9.17 / 2077 / 206.3 / 286.0 | 26.12 / 647 / 207.2 / 0.0 | 8.52 / 2284 / 206.2 / 62.0 |
| 2 | 128 | 64 | 113.51 / 572 / 208.7 / 0.0 | 33.71 / 1986 / 206.6 / 382.0 | 115.03 / 563 / 208.5 / 0.0 | 30.49 / 2210 / 206.4 / 62.0 |

## Interpretation

The cache avoids re-projecting and processing all prior tokens at every decode step, but full-cache storage grows with sequence length. The bounded cache retains at most W-1 past keys/values per layer (the current token supplies the remaining position); it changes the model attention pattern. GQA halves retained KV bytes here because it has half as many KV heads. Its current attention code repeats K/V heads and computes dense scores, and prefill and uncached sliding reference still form dense attention matrices: these numbers do not measure an optimized sparse kernel. Cache concatenation, copying, small matrix operations, token selection, and Python dispatch all cost time. Bounded caching is slower than full caching in some short runs. CPU results do not establish GPU throughput; GPU synchronization, kernel launch costs and allocator peaks would need separate measurement.

## Implementation issues found

Fixed mismatched Q/K normalization attribute names, made use_rope=False effective, and disabled autograd in generate_cached. Updated the old tuple-based cache test for dictionary metadata and W-1 eviction. Existing generate uses multinomial sampling and context cropping; generate_cached uses greedy selection and full-history or configured sliding attention. They therefore are not directly comparable without matching strategy and semantics. The standalone evict_kv helper uses slices, which can retain underlying storage, whereas model bounded cache clones the retained slices.

## Reproduce

From the repository root: `.venv/bin/python -B -u kv_cache_study.py`. It writes to this result directory. Existing files there are replaced on rerun; copy the directory first to preserve this run. Inspect correctness.json, environment.json and measurements.csv for individual measurements and conditions.
