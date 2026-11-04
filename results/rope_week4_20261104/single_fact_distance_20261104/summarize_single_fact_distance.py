"""Produce descriptive paired-seed results for the single-fact distance probe."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from corpus_sampler import digest

LABELS = {'fixed': 'Fixed RoPE', 'lerope_style': 'Shared log (LeRoPE-style)',
          'original_random_layer_direct': 'Random layer direct'}
COLORS = {'fixed': '#536170', 'lerope_style': '#2176ae', 'original_random_layer_direct': '#c45526'}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    directory = args.directory
    protocol = json.loads((directory / 'protocol.json').read_text())
    near = json.loads((directory / 'near_results.json').read_text())
    manifest = json.loads((directory / 'distance_manifest.json').read_text())
    assert near['all_passed'] and manifest['status'] == 'completed' and len(manifest['runs']) == 9
    assert digest(directory / 'near_results.json') == manifest['near_sha256']
    rows = list(near['rows'])
    for run in manifest['runs']:
        assert digest(directory / run['file']) == run['sha256']
        rows.extend(json.loads((directory / run['file']).read_text())['rows'])
    summaries = []
    for method in LABELS:
        for seed in (43, 44, 45):
            for gap in protocol['gaps']:
                selected = [r for r in rows if r['method'] == method and r['seed'] == seed and r['gap'] == gap]
                assert len(selected) == (16 if gap == 0 else 64)
                groups = {(r['name'], r['filler']) for r in selected}
                for name, filler in groups:
                    group = [r for r in selected if r['name'] == name and r['filler'] == filler]
                    assert sorted(r['gold'] for r in group) == [0, 1, 2, 3]
                    for r in group[1:]:
                        np.testing.assert_array_equal(r['erased_nll'], group[0]['erased_nll'])
                erased_accuracy = np.mean([int(np.argmin(r['erased_nll'])) == r['gold'] for r in selected])
                assert erased_accuracy == .25
                summaries.append(dict(method=method, seed=seed, gap=gap, cases=len(selected),
                                      correct=sum(r['correct'] for r in selected),
                                      accuracy=float(np.mean([r['correct'] for r in selected])),
                                      logprob_margin=float(np.mean([r['logprob_margin'] for r in selected])),
                                      evidence_logprob_gain=float(np.mean([r['evidence_logprob_gain'] for r in selected])),
                                      erased_accuracy=float(erased_accuracy),
                                      gold_answer_nll=float(np.mean([r['answer_nll'][r['gold']] for r in selected])),
                                      distance_min=min(r['distance_from_last_answer_token'] for r in selected),
                                      distance_max=max(r['distance_from_last_answer_token'] for r in selected),
                                      context_min=min(r['context_tokens'] for r in selected),
                                      context_max=max(r['context_tokens'] for r in selected),
                                      tied_best_cases=sum(r['tied_best'] > 1 for r in selected)))
    write_csv(directory / 'per_seed_summary.csv', summaries)
    filler_rows = []
    for method in LABELS:
        for seed in (43, 44, 45):
            for gap in protocol['gaps'][1:]:
                for filler in range(4):
                    group = [r for r in rows if r['method'] == method and r['seed'] == seed
                             and r['gap'] == gap and r['filler'] == filler]
                    assert len(group) == 16
                    filler_rows.append(dict(method=method, seed=seed, gap=gap, filler=filler,
                                            accuracy=float(np.mean([r['correct'] for r in group])),
                                            logprob_margin=float(np.mean([r['logprob_margin'] for r in group]))))
    write_csv(directory / 'per_filler_summary.csv', filler_rows)
    method_rows = []
    for method in LABELS:
        for gap in protocol['gaps']:
            group = [r for r in summaries if r['method'] == method and r['gap'] == gap]
            method_rows.append(dict(method=method, gap=gap,
                                   accuracy=float(np.mean([r['accuracy'] for r in group])),
                                   accuracy_seed_sd=float(np.std([r['accuracy'] for r in group], ddof=1)),
                                   logprob_margin=float(np.mean([r['logprob_margin'] for r in group])),
                                   evidence_logprob_gain=float(np.mean([r['evidence_logprob_gain'] for r in group]))))
    write_csv(directory / 'method_summary.csv', method_rows)
    endpoints = []
    for method in LABELS:
        for seed in (43, 44, 45):
            group = [r for r in summaries if r['method'] == method and r['seed'] == seed and r['gap'] in (512, 1024, 2048)]
            endpoints.append(dict(method=method, seed=seed,
                                  long_gap_accuracy=float(np.mean([r['accuracy'] for r in group])),
                                  long_gap_margin=float(np.mean([r['logprob_margin'] for r in group])),
                                  long_gap_evidence_gain=float(np.mean([r['evidence_logprob_gain'] for r in group]))))
    differences = []
    for method in ('lerope_style', 'original_random_layer_direct'):
        for seed in (43, 44, 45):
            candidate = next(r for r in endpoints if r['method'] == method and r['seed'] == seed)
            baseline = next(r for r in endpoints if r['method'] == 'fixed' and r['seed'] == seed)
            differences.append(dict(method=method, seed=seed,
                                    accuracy_difference=candidate['long_gap_accuracy'] - baseline['long_gap_accuracy'],
                                    margin_difference=candidate['long_gap_margin'] - baseline['long_gap_margin']))
    write_csv(directory / 'primary_endpoints.csv', endpoints)
    write_csv(directory / 'paired_differences.csv', differences)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    metrics = [('accuracy', 'Four-choice retrieval accuracy', 'Accuracy'),
               ('logprob_margin', 'Correct answer versus strongest wrong answer', 'Log-probability margin (nats)'),
               ('evidence_logprob_gain', 'Benefit of retaining the source fact', 'Gold log-probability gain (nats)')]
    for axis, (key, title, ylabel) in zip(axes, metrics):
        for method, label in LABELS.items():
            values = np.array([[r[key] for r in summaries if r['method'] == method and r['seed'] == seed] for seed in (43, 44, 45)])
            for line in values:
                axis.plot(protocol['gaps'], line, color=COLORS[method], alpha=.2, linewidth=1)
            axis.plot(protocol['gaps'], values.mean(0), 'o-', color=COLORS[method], label=label)
        axis.set(title=title, xlabel='Inserted neutral filler tokens', ylabel=ylabel, xscale='symlog')
        axis.grid(alpha=.2)
    axes[0].axhline(.25, color='black', linestyle='--', linewidth=.8, label='Fact-erased control')
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color='black', linewidth=.6)
    axes[2].axhline(0, color='black', linewidth=.6)
    fig.suptitle('Single-fact retrieval | All 9 checkpoints passed 16/16 short-distance questions\nBold lines: three-seed means; faint lines: individual seeds. Full forward passes at every length.', fontsize=12)
    fig.savefig(directory / 'single_fact_distance.png', dpi=180)
    fig.savefig(directory / 'single_fact_distance.svg')
    plt.close(fig)
    output = dict(status='completed', method_summary=method_rows, primary_endpoints=endpoints,
                  paired_differences=differences, near_passed=near['gates'],
                  total_evidence_present_cases=len(rows),
                  statement='Descriptive paired-seed analysis; no assumption that heads, templates or filler tokens are independent samples.')
    (directory / 'analysis.json').write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
