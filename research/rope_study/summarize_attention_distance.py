"""Summarize every head and seed of the locked post-hoc distance probe."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LABELS = {'fixed': 'Fixed RoPE', 'lerope_style': 'Shared log',
          'original_random_layer_direct': 'Random layer direct'}
COLORS = {'fixed': '#536170', 'lerope_style': '#2176ae',
          'original_random_layer_direct': '#c45526'}


def margins(scores, targets):
    correct = np.stack([score[..., target] for score, target in zip(scores, targets)])
    incorrect = scores.copy()
    for index, target in enumerate(targets):
        incorrect[index, ..., target] = -np.inf
    return correct - incorrect.max(axis=-1)


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reference_margins(scores, reference):
    chosen = np.take_along_axis(scores, reference[..., None], axis=-1)[..., 0]
    others = scores.copy()
    np.put_along_axis(others, reference[..., None], -np.inf, axis=-1)
    return chosen - others.max(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.directory / 'protocol.json').read_text())
    manifest = json.loads((args.directory / 'manifest.json').read_text())
    assert manifest['status'] == 'completed' and len(manifest['runs']) == 9
    gold = np.array([case['gold'] for case in protocol['cases']])
    targets = np.array([case['target'] for case in protocol['cases']])
    rows, head_rows, behavior_rows, geometry_rows = [], [], [], []
    for run in manifest['runs']:
        values = np.load(args.directory / run['result'])
        actual = margins(values['actual_scores'], targets)
        # Log-probability advantage over the strongest incorrect answer.
        answer_margin = margins(-values['answer_nll'], gold)
        accuracy = values['answer_nll'].argmin(-1) == gold[:, None]
        single_correct = values['single_record_nll'].argmin(-1) == np.arange(4)
        gate = single_correct.mean() >= .75 and accuracy[:, 0].mean() >= .75
        for index, gap in enumerate(protocol['gaps']):
            distance = values['actual_distances'][:, index]
            target_distance = np.array([distance[c, target].mean() for c, target in enumerate(targets)])
            behavior_rows.append(dict(method=run['method'], seed=run['seed'], gap=gap,
                                      context_min=int(values['context_lengths'][:, index].min()),
                                      context_max=int(values['context_lengths'][:, index].max()),
                                      target_distance_min=float(target_distance.min()),
                                      target_distance_max=float(target_distance.max()),
                                      correct=int(accuracy[:, index].sum()), cases=len(gold),
                                      accuracy=float(accuracy[:, index].mean()),
                                      answer_logprob_margin=float(answer_margin[:, index].mean()),
                                      single_record_correct=int(single_correct.sum()),
                                      passes_near_gate=bool(gate),
                                      mean_head_margin=float(actual[:, index].mean()),
                                      head_gold_top1=float((actual[:, index] > 0).mean())))
        scale = (np.linalg.norm(values['query'], axis=-1)
                 * np.linalg.norm(values['keys'], axis=-1).mean(axis=(-1, -2))
                 / np.sqrt(values['query'].shape[-1]))
        assert np.all(scale > 0)
        zero_scores = values['equal_replay'][:, 0, 0]
        reference = zero_scores.argmax(-1)
        unique = reference_margins(zero_scores, reference) > 1e-6
        for frequency_index, frequency_name in enumerate(('learned', 'initial', 'standard')):
            for distance_index, distance in enumerate(protocol['replay_distances']):
                score = values['equal_replay'][:, frequency_index, distance_index]
                margin = reference_margins(score, reference)
                geometry_rows.append(dict(method=run['method'], seed=run['seed'], frequency=frequency_name,
                                          distance=distance, eligible_pairs=int(unique.sum()),
                                          excluded_ties=int((~unique).sum()),
                                          reference_top1_retention=float((margin[unique] > 0).mean()),
                                          reference_margin=float(margin[unique].mean()),
                                          norm_scaled_reference_margin=float((margin / scale)[unique].mean())))
        for replay_name in ('equal_replay', 'shift_replay'):
            result = margins(values[replay_name], targets)
            # Equal-distance zero is invariant to frequency; defines the same eligible pairs.
            anchor = margins(values['equal_replay'][:, 0, 0], targets) > 0
            for frequency_index, frequency_name in enumerate(('learned', 'initial', 'standard')):
                for distance_index, distance in enumerate(protocol['replay_distances']):
                    margin = result[:, frequency_index, distance_index]
                    normalized = margin / scale
                    flips = float((margin[anchor] <= 0).mean()) if anchor.any() else None
                    rows.append(dict(method=run['method'], seed=run['seed'], replay=replay_name,
                                     frequency=frequency_name, distance=distance,
                                     mean_margin=float(margin.mean()),
                                     norm_scaled_margin=float(normalized.mean()),
                                     gold_top1=float((margin > 0).mean()),
                                     zero_distance_positive_pairs=int(anchor.sum()),
                                     zero_positive_flip_fraction=flips))
                    for layer in range(margin.shape[1]):
                        for head in range(margin.shape[2]):
                            head_rows.append(dict(method=run['method'], seed=run['seed'], replay=replay_name,
                                                  frequency=frequency_name, distance=distance, layer=layer, head=head,
                                                  mean_margin=float(margin[:, layer, head].mean()),
                                                  norm_scaled_margin=float(normalized[:, layer, head].mean()),
                                                  gold_top1=float((margin[:, layer, head] > 0).mean())))
    write_csv(args.directory / 'replay_summary.csv', rows)
    write_csv(args.directory / 'per_head_summary.csv', head_rows)
    write_csv(args.directory / 'behavior_summary.csv', behavior_rows)
    write_csv(args.directory / 'exploratory_geometry.csv', geometry_rows)
    summaries = []
    for method in LABELS:
        for distance in protocol['replay_distances']:
            selected = [row for row in rows if row['method'] == method and row['distance'] == distance
                        and row['replay'] == 'equal_replay' and row['frequency'] == 'learned']
            summaries.append(dict(method=method, distance=distance,
                                  mean_margin=float(np.mean([r['mean_margin'] for r in selected])),
                                  norm_scaled_margin=float(np.mean([r['norm_scaled_margin'] for r in selected])),
                                  gold_top1=float(np.mean([r['gold_top1'] for r in selected])),
                                  flip_fraction=float(np.mean([r['zero_positive_flip_fraction'] for r in selected]))))
    write_csv(args.directory / 'method_summary.csv', summaries)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    specifications = [('norm_scaled_margin', 'Frozen Q/K: gold minus strongest distractor', 'Norm-scaled logit margin'),
                      ('zero_positive_flip_fraction', 'Frozen Q/K: positive-at-zero pairs that flip', 'Flip fraction')]
    for method, label in LABELS.items():
        behavior = [r for r in behavior_rows if r['method'] == method]
        for axis, key, title, ylabel in [(axes[0, 0], 'accuracy', 'Actual forward: four-choice answer accuracy', 'Accuracy'),
                                         (axes[0, 1], 'head_gold_top1', 'Actual forward: gold span ranks first per head', 'Fraction of case/head pairs')]:
            points = np.array([[r[key] for r in behavior if r['seed'] == seed] for seed in (43, 44, 45)])
            for line in points:
                axis.plot(protocol['gaps'], line, color=COLORS[method], alpha=.20, linewidth=1)
            axis.plot(protocol['gaps'], points.mean(0), 'o-', label=label, color=COLORS[method])
            axis.set(title=title, xlabel='Inserted filler tokens', ylabel=ylabel)
        for axis, (key, title, ylabel) in zip(axes[1], specifications):
            selected = [r for r in rows if r['method'] == method and r['replay'] == 'equal_replay' and r['frequency'] == 'learned']
            points = np.array([[r[key] for r in selected if r['seed'] == seed] for seed in (43, 44, 45)])
            for line in points:
                axis.plot(protocol['replay_distances'], line, color=COLORS[method], alpha=.20, linewidth=1)
            axis.plot(protocol['replay_distances'], points.mean(0), 'o-', label=label, color=COLORS[method])
            axis.set(title=title, xlabel='Counterfactual query-key distance', ylabel=ylabel, xscale='symlog')
    axes[0, 0].axhline(.25, color='black', linestyle=':', linewidth=1, label='Random-choice reference')
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    axes[1, 0].axhline(0, color='black', linewidth=.6)
    for axis in axes.flat:
        axis.grid(alpha=.2)
    fig.suptitle('Post-hoc distance diagnostic | 9 final checkpoints | 16 balanced prompts\nThin lines: individual training seeds. Replay does not rerun the network at long context.', fontsize=12)
    fig.savefig(args.directory / 'distance_diagnostic.png', dpi=180)
    fig.savefig(args.directory / 'distance_diagnostic.svg')
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True, sharey=True)
    for axis, (method, label) in zip(axes, LABELS.items()):
        for frequency, linestyle, color in [('learned', '-', COLORS[method]), ('initial', '--', '#536170')]:
            selected = [r for r in geometry_rows if r['method'] == method and r['frequency'] == frequency]
            points = np.array([[r['reference_top1_retention'] for r in selected if r['seed'] == seed] for seed in (43, 44, 45)])
            for line in points:
                axis.plot(protocol['replay_distances'], line, color=color, alpha=.2, linestyle=linestyle)
            axis.plot(protocol['replay_distances'], points.mean(0), linestyle, marker='o', color=color, label=frequency)
        axis.set(title=label, xlabel='Counterfactual query-key distance', xscale='symlog', ylim=(0, 1.05))
        axis.grid(alpha=.2)
        axis.legend()
    axes[0].set_ylabel('Retention of the highest-scoring key at distance zero')
    fig.suptitle('Exploratory geometry | Identical final Q/K under learned vs initial frequencies\nThe reference key is model-defined, not the semantically correct answer.', fontsize=11)
    fig.savefig(args.directory / 'geometry_diagnostic.png', dpi=180)
    fig.savefig(args.directory / 'geometry_diagnostic.svg')
    plt.close(fig)
    print(json.dumps(dict(behavior=behavior_rows, selected_replay=[r for r in summaries if r['distance'] in (0, 128, 512, 1024, 4096)]), indent=2))


if __name__ == '__main__':
    main()
