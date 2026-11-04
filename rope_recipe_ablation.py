"""Controlled bias, learnable RoPE, and RMSNorm/LayerNorm ablations."""
import argparse
import csv
import json
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace
import torch
import experiments as ex
from activation_experiments import initialize
# Experimental options are implemented in the isolated research model.
from research.rope_study.model import GPT, TokenEmbedding
from generate import generate
from tokenizer import encode, build_vocab

ROOT = Path(__file__).resolve().parent
COMBINED = dict(activation='swiglu', ffn_bias=False, qk_norm=True,
                use_ffn_norm=True, tied_embedding=True, sliding_window=64, n_kv_heads=3)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu')
    p.add_argument('--tiny',action='store_true')
    a=p.parse_args()
    if a.steps<1: p.error('steps must be positive')
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=a.device=='mps')
    extra=('ffn_bias','qk_norm','use_ffn_norm','tied_embedding','sliding_window','n_kv_heads','attention_bias','head_bias','learnable_rope','norm_type','norm_bias','rope_shared_log')
    ex.MODEL_KEYS=(*ex.MODEL_KEYS,*extra)
    ex.BASE.update(ffn_bias=False,qk_norm=True,use_ffn_norm=True,tied_embedding=False,
                   sliding_window=None,n_kv_heads=None,attention_bias=False,head_bias=False,
                   learnable_rope=False,norm_type='rms',norm_bias=False,mtp_block_num=0,rope_shared_log=False)
    ex.BASE.update(d_model=384,n_heads=6,d_ff=1536,n_layers=8,batch_size=8,context_length=512)
    ex.VARIANTS={'rope_fixed':{},'lerope_style':{'rope_shared_log':True},'rope_random_learnable':{'learnable_rope':True}}
    fingerprints={}
    def paired_model(**config):
        model=GPT(**config)
        initialize(model,a.seed, embedding_type=TokenEmbedding)
        # Independent CPU RNG: do not perturb initialization or data RNG streams.
        from research.rope_study.model import RoPE
        generator = torch.Generator().manual_seed(a.seed + 100000)
        frequency_initial = {}
        for name, module in model.named_modules():
            if isinstance(module, RoPE) and config["learnable_rope"]:
                low = module.inv_freq.detach().min().log()
                high = module.inv_freq.detach().max().log()
                with torch.no_grad():
                    module.inv_freq.copy_(torch.exp(low + (high-low) * torch.rand(
                        module.inv_freq.shape, generator=generator)))
                frequency_initial[name] = module.inv_freq.detach().tolist()
        (a.output/f"initial_frequencies_direct{config['learnable_rope']}_log{config['rope_shared_log']}.json").write_text(
            json.dumps(dict(seed=a.seed, distribution="log-uniform over standard frequency range",
                            frequencies=frequency_initial), indent=2))
        # Initialization of the shared output head also initializes the tied embedding.
        import hashlib
        h=hashlib.sha256()
        for name,value in model.state_dict().items():
            if not name.startswith('mtp_'): h.update(name.encode()); h.update(value.numpy().tobytes())
        fingerprints['current']=h.hexdigest()
        return model
    ex.GPT=paired_model
    source=a.output/'source';source.mkdir()
    for name in ('model.py','experiments.py','rope_recipe_ablation.py','activation_experiments.py','generate.py','tokenizer.py'):
        shutil.copy2(
            ROOT/"research"/"rope_study"/"model.py" if name == "model.py" else ROOT/name,
            source/name,
        )
    paths=[ROOT/'data'/f'{name}_tokens.pt' for name in ('train','validation')]
    data=[torch.load(path,weights_only=True) for path in paths]
    hashes={path.name:ex.digest(path) for path in paths}
    with (ROOT/'data/bpe_merges.pkl').open('rb') as f: merges=pickle.load(f)
    vocab=build_vocab(merges);eos=256+len(merges)
    shutil.copy2(ROOT/'data/bpe_merges.pkl',source/'bpe_merges.pkl')
    records=[]
    args=SimpleNamespace(seed=a.seed,steps=a.steps,eval_interval=min(250,a.steps),eval_batches=20 if not a.tiny else 1,tiny=a.tiny,output=a.output,rope_no_decay=True,checkpoint_steps=(3000,10000,20000,30000,a.steps),schedule="cosine",warmup_steps=min(1000,max(1,a.steps//10)),betas=(0.9,0.95),grad_clip=1.0,frequency_grad_clip=1.0,keep_best=True,record_diagnostics=True)
    for variant in ex.VARIANTS:
        ex.run(args,variant,data,hashes,torch.device(a.device))
        out=a.output/f'{variant}_seed{a.seed}'
        ck=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=True);c=ck['config']
        model=GPT(**{k:c[k] for k in ex.MODEL_KEYS});model.load_state_dict(ck['model']);model.eval()
        samples=[]
        for prompt in ('Once upon a time','The little girl found','One day, a rabbit'):
            torch.manual_seed(2026)
            ids=generate(model,torch.tensor([encode(prompt,merges)]),100,c['context_length'],eos)[0].tolist()
            text=b''.join(vocab[i] for i in ids if i!=eos).decode('utf-8',errors='replace')
            samples.append(dict(prompt=prompt,seed=2026,text=text))
        (out/'samples.json').write_text(json.dumps(samples,indent=2,ensure_ascii=False))
        rows=list(csv.DictReader((out/'loss.csv').open()))
        records.append(dict(variant=variant,main_initial_sha256=fingerprints['current'],final_val_main_loss=float(rows[-1]['val_main_loss']),samples=samples))
        (a.output/'comparison.json').write_text(json.dumps(records,indent=2,ensure_ascii=False))
    print('Random-initialized learnable RoPE completed.',flush=True)
if __name__=='__main__':main()
