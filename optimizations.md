# Possible optimizations (deferred)

Measured on BabyLM (block_size 512, batch_size 7, MPS, 2 layers): one causal step takes
~0.15 s; the matching bidirectional step takes ~5 s with on average ~30 micro-batches
(15-70 depending on the docs). Building the micro-batches on CPU takes ~17 ms per step,
so the cost is GPU compute.

## 1. Only run the lm_head on target positions (bidirectional)

`GPT.forward` applies the lm_head to every position and ignores non-targets
(`targets == -1`) to keep shapes static for torch.compile. In bidirectional rows only
the last position of each prefix is a target (BabyLM: ~1 in 10-20 positions), so most
of the lm_head work (n_embd x vocab per position) is wasted. Option: the loader returns
a fixed-size, padded index tensor of target positions per micro-batch (e.g. size
`mb_rows * block_size // 2`, or bucketed), and the model gathers those before the
lm_head.

## 2. Avoid dense (B, T, T) attention over tiny chunks

Packed bidirectional rows hold many short prefixes (median doc ~12 positions), but SDPA
with a boolean mask computes full T x T attention per row. Options:
- a separate, shorter row length for bidirectional micro-batches (e.g. 128): less
  wasted attention, more rows; long prefixes then need a fallback row length;
- FlexAttention with a block mask built from `seg` (skips fully-masked blocks);
- varlen flash attention on CUDA (`cu_seqlens` from the chunk lengths).

## 3. Prefetch the next step's micro-batches

Batch construction is synchronous (~17 ms per bidirectional step, ~2 ms causal). A
background thread could build the next step while the GPU runs the current one.

## 4. Bidirectional eval cost

`estimate_loss` expands each of the `eval_iters` fixed causal batches per split, i.e.
~30x the forwards of a causal eval. Lower `eval_iters` or raise `eval_interval` for
bidirectional runs if eval dominates.
