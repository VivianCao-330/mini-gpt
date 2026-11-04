"""Post-hoc paired attention diagnostic on locked final checkpoints.

Extract post-QKnorm, pre-RoPE vectors without changing the forward pass.
Full-context runs measure task behavior; frozen-vector replay isolates rotation.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from corpus_sampler import digest
from evaluation_tokenizer import load_locked_tokenizer
from study_model import make_study_model
from tokenizer import encode

ROOT = Path(__file__).resolve().parent
ANSWERS = ("apple", "lemon", "peach", "plum")
NAMES = ("Lily", "Tom", "Max", "Jane")
GAPS = (0, 128, 512, 1024)
DISTANCES = (0, 1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def make_cases(merges):
    cases = []
    for rotation in range(4):
        text = ""
        spans = []
        for index, name in enumerate(NAMES):
            text += f"{name}'s basket held this fruit:\n"
            before = encode(text, merges)
            answer = ANSWERS[(index + rotation) % 4]
            text += answer + "\n"
            after = encode(text, merges)
            answer_ids = encode(answer, merges)
            assert after[:len(before)] == before
            assert after[len(before):len(before) + 3] == answer_ids
            spans.append(list(range(len(before), len(before) + 3)))
        memory = encode(text, merges)
        for target in range(4):
            question = f"{NAMES[target]}'s basket held this fruit:\n"
            cases.append(dict(id=f"rotation{rotation}_target{target}", text=text,
                              memory=memory, spans=spans, target=target,
                              gold=(target + rotation) % 4,
                              question=encode(question, merges), question_text=question))
    return cases


def rotate(vector, angle):
    pairs = vector.reshape(*vector.shape[:-1], -1, 2)
    first, second = pairs[..., 0], pairs[..., 1]
    return torch.stack((first * angle.cos() - second * angle.sin(),
                        first * angle.sin() + second * angle.cos()), dim=-1).flatten(-2)


def replay(query, keys, frequencies, distances):
    # Shapes L,H,D and L,H,candidate,token,D. Positive distance means key in past.
    angle = -distances[..., None] * frequencies[:, None, None, None, :]
    rotated = rotate(keys, angle)
    return (query[:, :, None, None, :] * rotated).sum(-1).mean(-1) / math.sqrt(query.shape[-1])


@torch.no_grad()
def forward_capture(model, ids, spans):
    captured = [[] for _ in model.blocks]
    handles = []
    for layer, block in enumerate(model.blocks):
        def capture(module, args, layer=layer):
            captured[layer].append(args[0].detach())
        handles.append(block.attention.rope.register_forward_pre_hook(capture))
    try:
        logits, cache = model(torch.tensor([ids]), use_cache=True)
    finally:
        for handle in handles:
            handle.remove()
    assert all(len(values) == 2 for values in captured)
    queries = torch.stack([values[0][0, :, -1] for values in captured])
    keys = torch.stack([values[1][0, :, spans, :] for values in captured])
    frequencies = torch.stack([block.attention.rope.frequency() for block in model.blocks])
    distances = (len(ids) - 1 - torch.tensor(spans)).float()[None, None, :, :]
    scores = replay(queries, keys, frequencies, distances)
    # Independently reconstruct real native RoPE scores from the returned KV cache.
    for layer, block in enumerate(model.blocks):
        rotated_query = block.attention.rope(queries[layer][None, :, None, :], position_offset=len(ids) - 1)
        actual = (rotated_query[0, :, 0, None, None, :] * cache[layer]['k'][0, :, spans, :]).sum(-1).mean(-1)
        torch.testing.assert_close(scores[layer], actual / math.sqrt(queries.shape[-1]), atol=3e-4, rtol=3e-4)
    return logits, cache, queries, keys, frequencies, scores, distances


@torch.no_grad()
def answer_losses(model, logits, cache, candidates):
    answers = torch.tensor(candidates)
    first = -logits[0, -1].log_softmax(-1)[answers[:, 0]]
    expanded_cache = [dict(k=entry['k'].expand(4, -1, -1, -1),
                           v=entry['v'].expand(4, -1, -1, -1),
                           next_position=entry['next_position'], start_position=entry['start_position'])
                      for entry in cache]
    remaining, _ = model(answers[:, :-1], past_key_values=expanded_cache, use_cache=True)
    losses = F.cross_entropy(remaining.flatten(0, 1), answers[:, 1:].flatten(), reduction='none').reshape(4, 2).sum(-1)
    result = first + losses
    assert torch.isfinite(result).all()
    return result.numpy()


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(20261104)
    torch.use_deterministic_algorithms(True)
    chosen = [run for run in json.loads(args.selection.read_text()) if run['choice'] == 'final']
    expected = {(method, seed) for method in ('fixed', 'lerope_style', 'original_random_layer_direct') for seed in (43, 44, 45)}
    assert len(chosen) == 9 and {(r['method'], r['seed']) for r in chosen} == expected
    for run in chosen:
        assert run['step'] == 36000
        for name, checksum in run['protocol']['sources'].items():
            source = ROOT / name
            if name == 'train_cuda.py':
                source = Path(run['checkpoint']).parent / 'source' / name
            assert digest(source) == checksum, str(source)
    merges, tokenizer_info = load_locked_tokenizer([r['protocol'] for r in chosen])
    candidates = [encode(answer, merges) for answer in ANSWERS]
    assert all(len(ids) == 3 for ids in candidates)
    cases = make_cases(merges)
    filler = encode(" The dog rested near the gate.", merges)
    filler = (filler * (max(GAPS) // len(filler) + 1))[:max(GAPS)]
    protocol = dict(status='locked_before_measurement', checkpoint_selection_sha256=digest(args.selection),
                    source_sha256=digest(Path(__file__)), tokenizer=tokenizer_info,
                    device='cpu', dtype='float32', threads=4, torch_version=str(torch.__version__),
                    gaps=GAPS, replay_distances=DISTANCES, cases=cases, filler_tokens=filler,
                    candidates=candidates, methods=sorted(expected),
                    definitions={
                        'gold_key': 'Three BPE tokens of the fruit attached to queried name; competing fruit spans are distractor keys.',
                        'logit': 'Mean of three scaled QK logits per candidate span, before softmax; all 8 layers and 6 heads retained.',
                        'margin': 'Gold span mean logit minus largest distractor span mean logit, per head.',
                        'equal_distance_replay': 'Frozen near-prompt Q/K; every candidate token placed at the same query-key distance. Diagnostic, not a realizable sequence.',
                        'shift_replay': 'Frozen near-prompt Q/K; add the same distance to all natural candidate offsets, preserving within-record spacing.',
                        'frequency_interventions': 'Replay learned, initialization, and standard frequencies with identical final-model Q/K. Not retrained baselines.',
                        'behavior': 'Four equal-three-token answer continuation NLLs, prefill once then cached decoding.',
                        'near_gate': 'Descriptive only: >=3/4 single-record answers and >=12/16 multi-record answers. No head selection.',
                        'inference_scope': 'Post-hoc synthetic diagnostic; fixed prompts and distances; no test corpus, tuning, or training.'})
    save_json(args.output / 'protocol.json', protocol)
    started = time.perf_counter()
    completed = []
    for run in chosen:
        name = f"{run['method']}_seed{run['seed']}"
        print('loading', name, flush=True)
        assert digest(Path(run['checkpoint'])) == run['checkpoint_sha256']
        checkpoint = torch.load(run['checkpoint'], map_location='cpu', weights_only=True)
        assert checkpoint['protocol'] == run['protocol'] and checkpoint['step'] == run['step']
        model = make_study_model(run['protocol']['model'], run['seed'], **run['protocol']['factors'])
        initial = torch.stack([block.attention.rope.frequency().detach().clone() for block in model.blocks])
        standard = torch.stack([block.attention.rope.base_frequency.detach().clone() for block in model.blocks])
        model.load_state_dict(checkpoint['model'], strict=True)
        model.eval()
        del checkpoint
        arrays = dict(actual_scores=[], actual_distances=[], answer_nll=[], equal_replay=[], shift_replay=[],
                      query=[], keys=[], context_lengths=[], single_record_nll=[])
        with torch.no_grad():
            for gold, answer in enumerate(ANSWERS):
                prompt = f"Lily's basket held this fruit:\n{answer}\nLily's basket held this fruit:\n"
                ids = encode(prompt, merges)
                logits, cache = model(torch.tensor([ids]), use_cache=True)
                arrays['single_record_nll'].append(answer_losses(model, logits, cache, candidates))
            for case_index, case in enumerate(cases):
                actual, offsets, losses, lengths = [], [], [], []
                for gap in GAPS:
                    ids = case['memory'] + filler[:gap] + case['question']
                    logits, cache, query, keys, learned, scores, distances = forward_capture(model, ids, case['spans'])
                    answer_nll = answer_losses(model, logits, cache, candidates)
                    if case_index == 0 and gap == 0:
                        # Cached continuation must agree with the ordinary full forward entry point.
                        full = model(torch.tensor([ids + candidates[0][:-1]]))
                        direct = F.cross_entropy(full[0, -3:], torch.tensor(candidates[0]), reduction='sum')
                        np.testing.assert_allclose(answer_nll[0], direct.item(), atol=3e-4, rtol=3e-4)
                    actual.append(scores.numpy())
                    offsets.append(distances[0, 0].numpy())
                    losses.append(answer_nll)
                    lengths.append(len(ids))
                    if gap == 0:
                        arrays['query'].append(query.numpy())
                        arrays['keys'].append(keys.numpy())
                        equal, shifted = [], []
                        for frequency in (learned, initial, standard):
                            equal.append(torch.stack([replay(query, keys, frequency, torch.full_like(distances, distance)) for distance in DISTANCES]).numpy())
                            shifted.append(torch.stack([replay(query, keys, frequency, distances + distance) for distance in DISTANCES]).numpy())
                        arrays['equal_replay'].append(equal)
                        arrays['shift_replay'].append(shifted)
                arrays['actual_scores'].append(actual)
                arrays['actual_distances'].append(offsets)
                arrays['answer_nll'].append(losses)
                arrays['context_lengths'].append(lengths)
                print(name, 'case', case_index + 1, '/', len(cases), 'elapsed', round(time.perf_counter() - started, 1), flush=True)
        output = {key: np.asarray(value) for key, value in arrays.items()}
        output.update(learned_frequency=learned.numpy(), initial_frequency=initial.numpy(), standard_frequency=standard.numpy())
        assert all(np.isfinite(value).all() for value in output.values())
        if run['method'] == 'fixed':
            np.testing.assert_array_equal(output['equal_replay'][:, 0], output['equal_replay'][:, 1])
            np.testing.assert_array_equal(output['equal_replay'][:, 0], output['equal_replay'][:, 2])
        np.savez_compressed(args.output / f'{name}.npz', **output)
        completed.append(dict(method=run['method'], seed=run['seed'], checkpoint=run['checkpoint'],
                              checkpoint_sha256=run['checkpoint_sha256'], step=run['step'],
                              result=f'{name}.npz', result_sha256=digest(args.output / f'{name}.npz')))
        save_json(args.output / 'manifest.json', dict(status='running', runs=completed, elapsed_seconds=time.perf_counter() - started))
        del model
    save_json(args.output / 'manifest.json', dict(status='completed', runs=completed, elapsed_seconds=time.perf_counter() - started))


if __name__ == '__main__':
    main()
