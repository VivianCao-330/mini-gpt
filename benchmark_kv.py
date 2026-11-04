
import time
import statistics

import torch

from model import GPT
from generate import generate_cached


@torch.inference_mode()
def generate_uncached_greedy(model, prompt, max_new_tokens):
    model.eval()
    generated = prompt.clone()

    for _ in range(max_new_tokens):
        logits = model(generated)

        next_token = torch.argmax(
            logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        generated = torch.cat(
            [generated, next_token],
            dim=1
        )

    return generated


def benchmark(fn, device):
    if device.type == "mps":
        torch.mps.synchronize()

    start = time.perf_counter()
    output = fn()

    if device.type == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    return elapsed, output


def main():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    model = GPT(
        vocab_size=513,
        d_model=384,
        n_heads=6,
        n_kv_heads=2,
        d_ff=1536,
        n_layers=8,
        sliding_window=None
    ).to(device)

    model.eval()

    prompt_length = 32
    max_new_tokens = 64

    prompt = torch.randint(
        0, 513, (1, prompt_length),
        device=device
    )

    def uncached_run():
        return generate_uncached_greedy(
            model, prompt, max_new_tokens
        )

    def cached_run():
        return generate_cached(
            model, prompt, max_new_tokens
        )

    # Warm up both execution paths.
    for _ in range(2):
        uncached_run()
        cached_run()

    uncached_times = []
    cached_times = []

    for _ in range(5):
        t1, out1 = benchmark(uncached_run, device)
        t2, out2 = benchmark(cached_run, device)

        assert torch.equal(out1, out2)

        uncached_times.append(t1)
        cached_times.append(t2)

    uncached_median = statistics.median(uncached_times)
    cached_median = statistics.median(cached_times)

    print("Device:", device)
    print("Prompt length:", prompt_length)
    print("New tokens:", max_new_tokens)

    print(f"Uncached median: {uncached_median:.4f}s")
    print(f"Cached median:   {cached_median:.4f}s")

    print(
        f"Speedup: {uncached_median / cached_median:.2f}x"
    )

    print(
        f"Cached throughput: "
        f"{max_new_tokens / cached_median:.1f} tokens/s"
    )

    print("Benchmark and equivalence tests passed!")


if __name__ == "__main__":
    main()
