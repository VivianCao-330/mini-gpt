"""Locked short-control-first, single-fact retrieval evaluation. No training."""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from attention_distance_probe import ANSWERS, NAMES, answer_losses, save_json
from corpus_sampler import digest
from evaluation_tokenizer import load_locked_tokenizer
from study_model import make_study_model
from tokenizer import encode

ROOT = Path(__file__).resolve().parent
GAPS = (0, 16, 64, 128, 256, 512, 1024, 2048)
FILLER_BANKS = (
    ("The dog rested near the gate.", "A bird flew over the roof.",
     "The wind moved the leaves.", "A little cloud crossed the sky.",
     "The path led to a quiet hill.", "The sun was warm that day."),
    ("The door was open.", "A toy lay on the floor.",
     "The clock made a soft sound.", "The window let in the light.",
     "A book was on the chair.", "The room was quiet and warm."),
    ("A small boat crossed the lake.", "The water made a soft sound.",
     "A fish swam under a rock.", "The sky was clear that day.",
     "The waves moved toward the shore.", "The sand felt warm."),
    ("The rabbit ran down the path.", "A tree stood near the fence.",
     "The grass moved in the wind.", "A butterfly flew past the flowers.",
     "The moon rose over the hill.", "The stars began to shine."),
)


def inputs(merges):
    memories = []
    for name in NAMES:
        question = f"{name}'s basket held this fruit:\n"
        for gold, answer in enumerate(ANSWERS):
            memory = question + answer + '\n'
            memory_ids = encode(memory, merges)
            query_ids = encode(question, merges)
            answer_start = len(encode(question, merges))
            assert memory_ids[answer_start:answer_start + 3] == encode(answer, merges)
            assert memory_ids + query_ids == encode(memory + question, merges)
            memories.append(dict(name=name, gold=gold, answer=answer, text=memory,
                                 memory=memory_ids, query=query_ids,
                                 answer_last_position=answer_start + 2))
    fillers = []
    for index, sentences in enumerate(FILLER_BANKS):
        generator = random.Random(20261105 + index)
        text = '\n' + ' '.join(generator.choice(sentences) for _ in range(1000))
        assert all(answer not in text.lower() for answer in ANSWERS)
        assert all(name.lower() not in text.lower() for name in NAMES)
        tokens = encode(text, merges)
        assert len(tokens) >= max(GAPS)
        fillers.append(dict(id=index, sentences=sentences, tokens=tokens[:max(GAPS)]))
    null_text = 'The door was open. The room was quiet. ' * 10
    null_tokens = encode(null_text, merges)
    return memories, fillers, null_tokens


def load_model(run):
    assert digest(Path(run['checkpoint'])) == run['checkpoint_sha256']
    checkpoint = torch.load(run['checkpoint'], map_location='cpu', weights_only=True)
    assert checkpoint['step'] == 36000 and checkpoint['protocol'] == run['protocol']
    model = make_study_model(run['protocol']['model'], run['seed'], **run['protocol']['factors'])
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval()


@torch.no_grad()
def score(model, ids, candidates):
    logits, cache = model(torch.tensor([ids]), use_cache=True)
    return answer_losses(model, logits, cache, candidates).tolist()


def observation(run, case, filler, gap, ids, nll, erased_nll):
    gold = case['gold']
    incorrect = [value for index, value in enumerate(nll) if index != gold]
    prediction = int(np.argmin(nll))
    return dict(method=run['method'], seed=run['seed'], name=case['name'], gold=gold,
                filler=filler, gap=gap, context_tokens=len(ids),
                distance_from_last_answer_token=len(ids) - 1 - case['answer_last_position'],
                answer_nll=nll, erased_nll=erased_nll, prediction=prediction,
                correct=prediction == gold,
                tied_best=int(sum(abs(value - min(nll)) < 1e-7 for value in nll)),
                logprob_margin=min(incorrect) - nll[gold],
                evidence_logprob_gain=erased_nll[gold] - nll[gold])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('near', 'distance'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    chosen = [r for r in json.loads(args.selection.read_text()) if r['choice'] == 'final']
    assert len(chosen) == 9
    assert {(r['method'], r['seed']) for r in chosen} == {
        (method, seed) for method in ('fixed', 'lerope_style', 'original_random_layer_direct')
        for seed in (43, 44, 45)}
    for run in chosen:
        for name, checksum in run['protocol']['sources'].items():
            source = Path(run['checkpoint']).parent / 'source' / name if name == 'train_cuda.py' else ROOT / name
            assert digest(source) == checksum
    merges, tokenizer = load_locked_tokenizer([r['protocol'] for r in chosen])
    memories, fillers, null_tokens = inputs(merges)
    candidates = [encode(answer, merges) for answer in ANSWERS]
    assert all(len(candidate) == 3 for candidate in candidates)
    started = time.perf_counter()
    if args.stage == 'near':
        args.output.mkdir(parents=True, exist_ok=False)
        protocol = dict(source_sha256=digest(Path(__file__)), selection_sha256=digest(args.selection),
                        scorer_sha256=digest(ROOT / 'attention_distance_probe.py'),
                        tokenizer=tokenizer, torch_version=str(torch.__version__), device='cpu', dtype='float32',
                        gaps=GAPS, memories=memories, fillers=fillers, null_tokens=null_tokens,
                        design='Single fact repeated query; four equal-length candidate continuations. All models and cases retained.',
                        hypothesis='Random learned frequency recipe preserves single-fact answer accuracy better than fixed RoPE as distance increases.',
                        primary_endpoint='Per-seed average accuracy at gaps 512,1024,2048; random minus fixed, all three paired seeds reported.',
                        secondary='Accuracy and log-probability margin at every gap; gold log-probability gain over same-length erased-memory control.',
                        near_gate='Every checkpoint must score >=12/16 at gap0, before any nonzero gap evaluation. If gate fails, stop and report.',
                        null_control='Replace all memory tokens by equally long neutral prefix, keeping query, filler and total length identical; four gold labels are balanced.',
                        limitations=['Task designed after previous failed probe; exploratory study',
                                     'Constrained candidate scoring, not free generation or multi-fact binding',
                                     'Four names, four fruits and four filler streams; observations are dependent',
                                     'Paired recipe comparison changes more than learnability alone; no causal attribution to frequency training',
                                     'Neutral prefix and filler may end mid-sentence at a BPE boundary',
                                     'Gap is inserted filler length; actual token distances are recorded'])
        save_json(args.output / 'protocol.json', protocol)
        shutil.copyfile(__file__, args.output / Path(__file__).name)
        rows, gates = [], []
        for run in chosen:
            model = load_model(run)
            cache = {}
            model_rows = []
            for case in memories:
                ids = case['memory'] + case['query']
                null_ids = null_tokens[:len(case['memory'])] + case['query']
                assert len(ids) == len(null_ids)
                key = tuple(null_ids)
                if key not in cache:
                    cache[key] = score(model, null_ids, candidates)
                row = observation(run, case, -1, 0, ids, score(model, ids, candidates), cache[key])
                model_rows.append(row)
            correct = sum(row['correct'] for row in model_rows)
            gates.append(dict(method=run['method'], seed=run['seed'], correct=correct, total=16,
                              passed=correct >= 12, checkpoint_sha256=run['checkpoint_sha256']))
            rows.extend(model_rows)
            print(run['method'], run['seed'], 'near', correct, '/16', flush=True)
            save_json(args.output / 'near_results.json', dict(status='running', rows=rows, gates=gates))
            del model
        save_json(args.output / 'near_results.json', dict(status='completed', rows=rows, gates=gates,
                  all_passed=all(gate['passed'] for gate in gates), elapsed_seconds=time.perf_counter() - started))
    else:
        protocol = json.loads((args.output / 'protocol.json').read_text())
        assert protocol['source_sha256'] == digest(Path(__file__))
        assert protocol['selection_sha256'] == digest(args.selection)
        assert protocol['scorer_sha256'] == digest(ROOT / 'attention_distance_probe.py')
        near = json.loads((args.output / 'near_results.json').read_text())
        assert near['status'] == 'completed' and near['all_passed'], 'Short-distance gate failed; do not run far tests'
        manifest_path = args.output / 'distance_manifest.json'
        assert not manifest_path.exists(), 'Refusing to overwrite distance measurements'
        manifest = dict(status='running', near_sha256=digest(args.output / 'near_results.json'), runs=[])
        save_json(manifest_path, manifest)
        for run in chosen:
            model = load_model(run)
            rows = []
            for gap in GAPS[1:]:
                null_cache = {}
                for filler in fillers:
                    for case in memories:
                        ids = case['memory'] + filler['tokens'][:gap] + case['query']
                        null_ids = null_tokens[:len(case['memory'])] + filler['tokens'][:gap] + case['query']
                        assert len(ids) == len(null_ids)
                        key = tuple(null_ids)
                        if key not in null_cache:
                            null_cache[key] = score(model, null_ids, candidates)
                        rows.append(observation(run, case, filler['id'], gap, ids,
                                                score(model, ids, candidates), null_cache[key]))
                print(run['method'], run['seed'], 'gap', gap, 'accuracy',
                      sum(row['correct'] for row in rows[-64:]) / 64,
                      'elapsed', round(time.perf_counter() - started, 1), flush=True)
            filename = f"{run['method']}_seed{run['seed']}.json"
            save_json(args.output / filename, dict(method=run['method'], seed=run['seed'],
                      checkpoint_sha256=run['checkpoint_sha256'], rows=rows))
            manifest['runs'].append(dict(method=run['method'], seed=run['seed'], file=filename,
                                         sha256=digest(args.output / filename)))
            manifest['elapsed_seconds'] = time.perf_counter() - started
            save_json(manifest_path, manifest)
            del model
        manifest['status'] = 'completed'
        save_json(manifest_path, manifest)


if __name__ == '__main__':
    main()
