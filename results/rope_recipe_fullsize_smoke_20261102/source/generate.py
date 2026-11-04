import torch
from model import GPT
def generate(
    model,
    prompt_ids,
    max_new_tokens,
    context_window,
    eos_id=None
):
    model.eval()

    if prompt_ids.shape[0] != 1:
        raise ValueError(
            "This EOS-aware generator currently supports batch size 1."
        )

    token_ids = prompt_ids.clone()

    with torch.no_grad():
        for _ in range(max_new_tokens):

            context = token_ids[:, -context_window:]

            logits = model(context)

            next_logits = logits[:, -1, :]

            probabilities = torch.softmax(
                next_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            )

            token_ids = torch.cat(
                [token_ids, next_token],
                dim=1
            )

            if eos_id is not None:
                if next_token.item() == eos_id:
                    break

    return token_ids

if __name__ == "__main__":
    torch.manual_seed(42)

    model = GPT(
        vocab_size=271,
        d_model=32,
        n_heads=4,
        d_ff=128,
        n_layers=2
    )

    weights = torch.load(
        "gpt_smoke_test.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(weights)

    prompt = torch.tensor([[10, 20, 30]])

    generated = generate(
        model=model,
        prompt_ids=prompt,
        max_new_tokens=5,
        context_window=16
    )

    print("Original prompt:", prompt.tolist())
    print("Generated sequence:", generated.tolist())

    assert generated.shape == (1, 8)
    assert torch.equal(generated[:, :3], prompt)

    print("Generation test passed!")
@torch.inference_mode()
def generate_cached(
        model,
        prompt_ids,
        max_new_tokens,
        eos_id=None
):
    if prompt_ids.ndim != 2 or prompt_ids.shape[0]!=1:
        raise ValueError("Expected prompt_ids shape(1,T)")
    if prompt_ids.shape[1] == 0:
        raise ValueError("Prompt must contain at least one token")
    if max_new_tokens<0:
        raise ValueError("max_new_tokens must be nonnegative")
    model.eval()
    generated=prompt_ids.clone()
    if max_new_tokens == 0:
        return generated
    #prefill:process the prompt once.
    logits, cache=model(
        prompt_ids,
        use_cache=True
    )
    for step in range(max_new_tokens):
        next_token=torch.argmax(
            logits[:,-1,:],
            dim=-1,
            keepdim=True
        )
        generated=torch.cat([generated, next_token],dim=1)
        if eos_id is not None and next_token.item() == eos_id:
            break
        #No need to process the final token if
        #no additional prediction will be requested.
        if step==max_new_tokens-1:
            break
        logits,cache=model(
            next_token,
            past_key_values=cache,
            use_cache=True
        )
    return generated
def evict_kv(cache, window_size):
    """
    Keep the most recent W-1 K/V positions.
    Intended for one-token-at-a-time decoding. 
    """
    if window_size<1:
        raise ValueError("window_size must be positive")
    keep=window_size-1
    if keep==0:
        k=cache["k"][:,:,:0,:]
        v=cache["v"][:,:,:0,:]
    else:
        k=cache["k"][:,:,-keep:,:]
        v=cache["v"][:,:,-keep:,:]
    next_position=cache["next_position"]
    return{
        "k":k,
        "v":v,
        "start_position":next_position - k.shape[2],
        "next_position":next_position
    }
