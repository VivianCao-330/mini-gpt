# mini-GPT project instructions

## Checkpoint retention — required for future experiments

Read and follow [the checkpoint retention policy](README.md#checkpoint-retention) before designing, launching, downloading or archiving an experiment. This is the user's standing storage preference, effective 2026-11-09.

- Completed runs retain **one model checkpoint plus metadata** by default. Keep the development-selected best when it is the model selected for use, or the last checkpoint for a fixed-endpoint study or a run without development selection. Keep both only when each has a distinct, documented use. A checkpoint serving both roles needs one copy. Preserve other evaluation steps, scores, and outputs in the evidence archive.
- Full training state is for active/interrupted runs, explicitly planned continuation, or specific exact-resume verification. Record the reason and a review/release condition for exceptions; do not retain every completed seed's optimizer “just in case.”
- New runners must include verified completion-time archival and bounded rolling checkpoints. Budget peak and final local/remote storage before launch; do not download another full-state copy of every completed run.
- **Launch future experiments through `python -m engines.checkpoints --results-root <run-output-root> --expected-runs <N> -- <foreground training command>`**, or integrate `engines.checkpoints.archive_completed(...)` after all workers and final evaluations have joined. Use the executable workflow in the policy below. Do not use a bare old runner and assume it archives automatically. An archive failure is a failed completion step; inspect `managed_execution.json` / `archive_summary.json`, preserve originals, and resolve it before reporting archival complete.
- Each new run must emit `result.json` or `manifest.json` with `status: completed` and `config.steps` / `config.max_steps`, plus supported checkpoint names and model/config/step fields. Use `checkpoint_retention.json` for explicit full-state exceptions. Custom/frozen models require the matching verification factory; never bypass verification to force deletion.
- Verify retained parameters and buffers, reloadability, hashes and current recovery mappings before retiring full state. Do not silently treat a weights archive as an exact-resume checkpoint.
- Keep one canonical evidence archive per research question under `reports/results/`, linked from `reports/results/README.md`. Preserve unique data, logs, figures, failed controls and provenance.
- Do not edit learner-owned model/training code or frozen historical sources to implement this policy without authorization. For an existing runner lacking archival, arrange a separate verified post-run archival step; document its completion rather than claiming the runner already implements it.

For experiment recipe choices, also consult [experiment defaults](README.md#experiment-defaults); preserve already-frozen study protocols.

For every new study, follow the [experiment recording guide](README.md#实验怎么记) when planning runs and publishing their results. Use the existing evidence archive, weight index and living report for that research question when available.


## Living technical reports

Maintain exactly three long-lived Markdown reports: `reports/ablations.md`,
`reports/scaling_lab.md`, and `reports/innovative_experiments.md`.
Keep `reports/scaling_lab.md` and its PDF focused on TinyStories scaling.
Keep 408M pretraining and Base evaluations in their study archive and
archived full retrospective. Use `reports/sft_retrospective.md` and its PDF
for the concise SFT retrospective. Keep detailed evidence and frozen sources
in the post-training archive.
Record material changes in the research decisions in the relevant report.
Capture the previous expectation, the evidence that changed it, the current
decision, and what remains open. Mark proposals as untested until evaluated.
Before freezing newly authored training or evaluation questions, show Vivian
representative prompts, expected answers, and scoring criteria for each task.
Show matched training and evaluation examples, including relevant negative
cases. Give her a chance to review the samples before a training run.
For each experiment, provide absolute workspace file links Vivian can open in
VS Code for the training data, evaluation data, scoring code, and per-question
outputs. Keep the exact scripts used in an accessible local study folder.
When a task changes experiment evidence, evaluation, or interpretation, update the
relevant existing report as part of that task. Frequency RoPE and quarter-cosine
belong in innovative experiments. Lead with findings, evidence and decisions;
then document the question, controlled settings, results/curves, diagnosis,
interpretation changes and source links. Keep the actual evaluation split name.
Per-study frozen protocols, reports and source remain provenance; do not duplicate
raw data or overwrite historical evidence to update the living narrative.
