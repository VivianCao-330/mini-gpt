# Single-fact retrieval across distance

Evaluation date 2026-11-04. Existing final checkpoints, three methods, three training seeds. This follow-up supplies a task that all nine models solve at short distances, then measures the effect of increasing distance through full forward passes.

**Main finding**

The random learned-frequency recipe recovered a single fact more accurately than fixed RoPE at some distances beyond the training context. Mean accuracy was 86.98% versus 55.73% with 512 inserted tokens, and 51.56% versus 26.56% with 1,024 inserted tokens. The advantage at 1,024 tokens was concentrated in two training seeds. At 2,048 inserted tokens, all methods approached the 25% four-choice reference level.

This supports a limited retrieval benefit for the complete random-frequency recipe on this task. It does not establish that learning frequencies alone caused the benefit, or that preserving the original Q/K ranking explains it.

**The hypothesis and why a new task was needed**

Our motivating hypothesis was that adapting RoPE frequencies could help the model recover relevant information across larger distances. The earlier four-fact test asked the model to associate different people with different fruits. All nine checkpoints scored only 4/16 even without inserted filler, so that experiment could not reliably isolate distance-related failure. That failed control remains part of the experimental record.

The present task keeps one source fact and repeats its sentence prefix after neutral text. The operational hypothesis is that the random learned-frequency recipe retains answer accuracy better than fixed RoPE as this gap increases. A separate mechanistic hypothesis proposes that this happens by preserving preferred Q/K matches. The previous fixed-vector diagnostics did not establish that mechanism; the present experiment measures end-to-end behavior.

This is an exploratory follow-up designed after the earlier diagnostics. The complete task, lengths, controls, gate and primary endpoint were saved before this evaluation. Nonzero distances were evaluated only after all nine models passed the short-distance gate. There was no prompt selection based on the new long-distance results.

**A concrete example**

```text
Lily's basket held this fruit:
apple

[neutral text of a specified token length]

Lily's basket held this fruit:
```

The evaluator scores four possible continuations, `apple`, `lemon`, `peach`, and `plum`. Each answer has three tokens under the original training tokenizer. The model is correct when the source fruit has the lowest total continuation NLL. This measures constrained answer ranking; it does not measure unrestricted generation or following a new instruction.

The source uses each of four names with each of four fruits, giving 16 balanced fact/query pairs. For every nonzero gap, each pair is evaluated with four predetermined neutral filler streams, giving 64 cases per checkpoint per gap. The filler streams describe ordinary outdoor, room, lake and garden scenes, contain none of the candidate fruits or queried names, and use fixed random seeds to choose sentences. Each larger gap uses a longer prefix of the same stream.

**Short-distance calibration and evidence controls**

Before evaluating any nonzero gap, the predefined gate required every checkpoint to answer at least 12/16 zero-gap questions correctly. All nine scored 16/16. These prompts have 40–42 tokens and the last source-answer token is 19–20 positions before the query endpoint.

For every condition, an erased-fact control replaces the source record with the same number of neutral tokens. Filler, query and total context length remain identical. With the source fruit absent, the same control is paired with all four balanced answer labels; accuracy is exactly 25% at every method, seed and gap. This documents the effect of supplying the fact while controlling length and answer-label balance. The neutral replacement also changes the source text's semantics and may end mid-sentence, so its log-probability effect is an operational intervention rather than a uniquely isolated memory mechanism.

**Evaluation design**

- Methods are fixed RoPE, standard-initialized globally shared log frequencies (`lerope_style`), and random-initialized layer-specific direct frequencies (`original_random_layer_direct`).
- All checkpoints are the previously locked final models at step 36,000, with seeds 43, 44 and 45. Training context length was 512.
- Inserted gaps are 0, 16, 64, 128, 256, 512, 1,024 and 2,048 tokens. Actual context length is gap + 40–42, and the distance from the final source-answer token is gap + 19–20. A gap of 512 is already beyond the training context.
- The primary endpoint, fixed before measuring distance outcomes, is mean accuracy across gaps 512, 1,024 and 2,048, compared within each training seed.
- Secondary results include accuracy at every gap, the correct answer's log-probability margin over the strongest wrong answer, and its log-probability gain over the erased-fact control.
- Every condition uses a full prompt forward pass and cached continuation scoring. These measurements allow the entire network's representations to respond to the changed context.

**Accuracy by distance**

Values are means across the three training seeds. Each nonzero cell combines 64 cases per seed; the zero-gap cells use 16 unique cases per seed.

| Inserted tokens | Fixed RoPE | Shared log | Random layer direct |
| ---: | ---: | ---: | ---: |
| 0 | 100.00% | 100.00% | 100.00% |
| 16 | 100.00% | 100.00% | 100.00% |
| 64 | 100.00% | 99.48% | 100.00% |
| 128 | 100.00% | 98.96% | 100.00% |
| 256 | 100.00% | 98.96% | 100.00% |
| 512 | 55.73% | 83.85% | 86.98% |
| 1,024 | 26.56% | 30.73% | 51.56% |
| 2,048 | 25.00% | 24.48% | 26.56% |

![Single-fact retrieval curves](single_fact_distance.png)

Bold curves show three-seed means; faint curves show individual seeds. The correct-answer margin is

\[
\log p(a_{\mathrm{gold}}\mid x)-\max_{a\ne a_{\mathrm{gold}}}\log p(a\mid x).
\]

It sums log probabilities over all three answer tokens. The erased-fact gain is the gold answer's log probability with the source present minus its log probability with the source erased. Both are in nats. All candidate strings have equal token length.

At gap 1,024, the mean margin is -2.179 for fixed RoPE, -2.842 for shared log, and +0.287 for random layer direct. The respective erased-fact gains are +0.575, +1.085 and +4.092 nats. These aggregate measures describe source dependence and answer separation; they retain substantial seed variation.

**Training-seed variation**

| Seed | Fixed at 512 | Random at 512 | Fixed at 1,024 | Random at 1,024 |
| ---: | ---: | ---: | ---: | ---: |
| 43 | 50.00% | 100.00% | 25.00% | 92.19% |
| 44 | 56.25% | 89.06% | 25.00% | 37.50% |
| 45 | 60.94% | 71.88% | 29.69% | 25.00% |

Random layer direct improves over fixed RoPE in all three seeds at gap 512, and in two of three at gap 1,024. The sample standard deviation across seeds at 1,024 is 35.73 percentage points for random layer direct. Its mean should therefore be read alongside the individual runs.

For the primary endpoint averaging gaps 512, 1,024 and 2,048, fixed, shared log and random layer direct score 35.76%, 46.35% and 55.03%, respectively. Random-minus-fixed differences are +39.58, +16.15 and +2.08 percentage points for seeds 43, 44 and 45. Shared-log-minus-fixed differences are +15.10, +1.04 and +15.62 points. These are descriptive paired differences, not a claim of statistical significance.

At gap 1,024, random layer direct also has a higher three-seed mean than fixed RoPE within each of the four filler streams. Those streams are deliberately small synthetic variations, not an independent natural-text benchmark. Full breakdowns are retained in the CSV files.

**What this says about the hypotheses**

| Question | Evidence from these experiments | Interpretation |
| --- | --- | --- |
| Can the models solve the simpler task nearby? | All nine score 16/16 before distance testing. | This task supplies a usable short-distance control. |
| Does the random-frequency recipe help recover one fact as distance increases? | Higher accuracy at 512 in all seeds; higher primary endpoint in all seeds; mixed results at 1,024. | Positive, task-specific evidence with substantial seed variation. |
| Does the advantage persist at 2,048 inserted tokens? | Accuracies are approximately 25% for all methods. | No convincing extension to this range in this test. |
| Does frequency learning alone cause the gain? | The random recipe changes initialization, parameter sharing and parameterization; ordinary weights also co-adapt. | This comparison does not identify the individual causal contribution of learning frequencies. |
| Is improved preservation of the original key ranking the explanation? | Earlier frozen-Q/K rank results varied by distance and seed. | That mechanism remains unestablished. |
| Do the results prove broad long-context language understanding? | One fact, one repeated-query template, four candidate fruits. | The evidence applies to this constrained single-fact retrieval task. |

The new behavioral result can coexist with the earlier ranking result. In full forward passes, hidden states and Q/K change with the context, and the model can carry source information through multiple layers. Freezing Q/K and measuring how rotation changes one head's preferred key captures only part of that computation. Similarly, success with one fact does not demonstrate reliable binding among several competing records.

**Report-ready paragraph**

> We hypothesized that adapting RoPE frequencies could improve the recovery of information across longer contexts. Our initial multi-fact probe failed its short-distance control, so its distant failures could not be attributed specifically to positional limitations. We therefore evaluated a simpler, balanced single-fact continuation task on nine existing final checkpoints. All models answered all 16 short-distance questions correctly before longer distances were tested. With 512 and 1,024 neutral tokens inserted between the fact and query, the random learned-frequency recipe achieved mean accuracies of 86.98% and 51.56%, compared with 55.73% and 26.56% for fixed RoPE. The improvement occurred in all three seeds at 512 tokens and two of three at 1,024; all methods approached chance at 2,048. These results support a task-specific retrieval benefit over a limited distance range, but do not isolate frequency learning from the other recipe changes or establish preservation of key rankings as the mechanism.

**Limitations and reporting guidance**

This follow-up was motivated by earlier results and used a template whose single-fact version had already worked. The new distance evaluation was locked in advance, but the task is not an independently selected benchmark. The short gate conditions which task was studied; it should not be described as a general model capability test.

The 64 cases at a distance reuse four names, four fruits and four filler streams. Cases and distances are correlated, and there are only three training seeds. Accuracy ceiling effects at short distances limit comparisons there. The four-choice scoring does not assess free-form output quality. Growing filler changes both distance and intervening content, and the erased source control cannot distinguish direct attention to the source from information propagated through other positions. No new training or frequency-reset intervention was performed.

The report should retain the original hypothesis, the failed control, the revised test and the bounded positive result. A failed control means that a particular test is inconclusive about the intended mechanism; it need not erase the hypothesis. The present successful control permits a more informative behavioral comparison, while the mechanism remains a separate question.

**Reproduction and integrity**

The evaluation used CPU FP32, four threads and PyTorch 2.14.1. The distance stage took about 392.3 seconds; this is an execution log, not a controlled speed comparison. There are 144 unique zero-gap evidence-present evaluations and 4,032 nonzero-gap evaluations, totaling 4,176. Erased prompts were cached across the four balanced gold labels. No independent test corpus was consulted and no model was trained or selected using these results.

Checkpoint SHA256 values, training runtime source hashes, tokenizer identity, complete tokenized inputs and the gate are recorded. The distance manifest binds the completed near results by SHA256. Erased-control scores are identical across the four gold labels for every matched context. Long-context cached continuation scores were independently compared with ordinary full forward scoring for all four answers in one 2,048-gap case per checkpoint. See [verification.json](verification.json).

From the mini-gpt root, reproduce using a new output directory

```bash
.venv/bin/python research/rope_study/single_fact_distance_probe.py \
  --selection results/rope_week4_20261104/confirmation_evaluation_20261104/sealed_test/checkpoint_selection.json \
  --output results/rope_week4_20261104/single_fact_distance_repeat --stage near

.venv/bin/python research/rope_study/single_fact_distance_probe.py \
  --selection results/rope_week4_20261104/confirmation_evaluation_20261104/sealed_test/checkpoint_selection.json \
  --output results/rope_week4_20261104/single_fact_distance_repeat --stage distance

MPLCONFIGDIR=/tmp/mini-gpt-mpl .venv/bin/python \
  research/rope_study/summarize_single_fact_distance.py \
  results/rope_week4_20261104/single_fact_distance_repeat
```

- [Locked protocol and inputs](protocol.json)
- [Short-distance gate results](near_results.json)
- [Raw distance-result manifest](distance_manifest.json)
- [Per-seed results](per_seed_summary.csv)
- [Per-filler results](per_filler_summary.csv)
- [Primary endpoints](primary_endpoints.csv)
- [Paired method differences](paired_differences.csv)
- [Analysis data](analysis.json)
- [Earlier four-fact and frozen-vector diagnostics](../attention_distance_20261104/REPORT_ADDENDUM.md)
