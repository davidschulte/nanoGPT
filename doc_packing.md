# Document-based data pipeline: plan, changes and considerations

Branch `doc-packing`. Initial commit `c50aa04` (2026-12-02), plus review fixes
(2026-12-03).

## Motivation

The old pipeline tokenized a dataset into one concatenated token stream and sampled
random `block_size` windows from it. Bidirectional training used a 2-chunk
`cutoff_idxs` scheme. This caused three problems:

- Documents were cut at arbitrary points and mixed with their neighbours.
- There was no notion of an epoch: there was no guarantee that every document is
  seen, or seen only once.
- Causal and bidirectional models trained on different, non-comparable sets of
  prediction targets.

The new goal:

1. Keep documents intact and pack as many as fit into the context window.
2. An epoch means the model has seen every document exactly once.
3. The bidirectional model trains on **exactly the same learning signals per batch**
   as the causal model: for a document s_1..s_n it predicts s_2 from s_1, s_3 from
   s_1 s_2, and so on. Each prediction needs its own forward pass, because a
   bidirectional model has no causal mask and would otherwise see the future. The
   extra compute this costs is accepted.

## Decisions

These were settled one by one in the planning discussion.

| Topic | Decision |
|---|---|
| What is a document | One dataset row. For BabyLM that is one utterance or line. |
| Boundary tokens | Prepend BOS and append EOS (BOS = EOS = id 0). A document of n tokens gives n+1 signals, including predicting the first token and the end. |
| Causal batch | `batch_size` rows of `block_size`, with documents packed greedily in shuffled order. |
| Bidirectional batch | The same documents as the causal batch, expanded into all their prefixes and repacked. The target set is identical. |
| Cross-document attention (causal) | None. Each document gets its own causal mask and positions restart at 0. |
| Documents longer than the window | Dropped. This happens at load time, so changing `block_size` needs no re-prep. |
| Bidirectional compute | Fixed-size micro-batches (`bidir_micro_batch_size` rows) with gradient accumulation. |
| Training length | `num_epochs`. `max_iters` and `lr_decay_iters` are derived from it. |
| Epoch tail | A final partial step, so every document is seen exactly once. |
| Packing algorithm | Greedy in shuffled order: a new row starts when the next document doesn't fit. |
| Eval | A fixed subset: the first `eval_iters` causal batches of a fixed shuffle, for both val and train. |
| Gradient accumulation and DDP | Both kept. |
| Resume | No requirements. See "Resume" below for what was implemented. |
| Storage | Raw tokens plus document offsets. BOS and EOS are added at load time. |
| Scope | All custom datasets (babylm10m, tinystories, notalovesong). The old random-window and `cutoff_idxs` path is removed. |
| notalovesong | One sentence per document. Before, a document was 100 repeats of the sentence and longer than 512 tokens. |
| `block_size` | 512 (was 513 because of the old x/y shift). |
| Logging | Fractional epoch, cumulative signals, compute tokens and micro-steps per step, padding fraction. |

### Why fixed micro-batches for bidirectional

The alternative was a single forward pass over all expanded rows of a step.

Micro-batching:
- keeps memory constant and under your control;
- keeps tensor shapes static, so torch.compile builds one graph;
- produces the same gradients as the single pass, because each micro-batch returns
  a summed loss and the step divides by its total signal count. A per-micro-batch
  mean would weight the micro-batches wrongly.

It has three costs:
- the number of micro-steps per step varies;
- the last micro-batch is padded;
- a bit more code.

The single pass would have memory peaks set by the worst step (up to about 700 rows ×
512 at 8 causal rows) and would recompile for every new batch size.

## Data format

`data/common.py` writes the following files.

| File | Content |
|---|---|
| `{split}.bin` | Raw token ids of all documents concatenated, uint16, no BOS or EOS |
| `{split}_offsets.npy` | int64 document boundaries, length num_docs + 1. Document i is `tokens[offsets[i]:offsets[i+1]]` |
| `meta.pkl` | `vocab_size`, `bos_id`, `eos_id` |

Prepare scripts run as modules from the repo root so they can import the helper.
For example, `uv run python -m data.babylm10m.prepare`. The `.bin`, `.pkl` and
`.npy` files are gitignored.

## How batches are built (`dataloader.py`)

**A single document.** `[BOS, s_1, .., s_n, EOS]` has inputs `[BOS, s_1..s_n]`
(m = n + 1 positions) and targets `[s_1..s_n, EOS]`. That gives m signals.
Documents with m > `block_size` are dropped (`DocDataset.kept`).

**Epochs.**
- `EpochSchedule` permutes the kept documents with `rng([data_seed, 0, epoch])`.
- It packs them greedily into rows of `block_size` and groups the rows into causal
  batches of `batch_size` rows.
- One optimizer step uses `gradient_accumulation_steps` consecutive causal batches
  (the total over all ranks). Rank r takes batches r, r + world_size, and so on.
- Every rank computes the same packing, so each rank knows the global signal count
  of the step.
- If a rank has no batch in the final partial step, it runs one all-padding row so
  that DDP collectives stay in sync.

**Causal (`causal_batch`).**
- One forward pass per causal batch, of shape `(batch_size, block_size)`.
- `seg` holds a segment id per position and `pos` restarts at 0 for each document.
- Padding uses target -1 and seg -1. A partial batch is padded to full size to keep
  shapes static.

**Bidirectional (`bidir_microbatches`).**
- Each document of a causal batch is expanded into the prefixes `[BOS, s_1..s_{k-1}]`
  for k = 1..m.
- Each prefix has its target only at its last position.
- The prefixes are packed greedily into `block_size` rows, each with its own segment
  id, which gives a block-diagonal mask.
- The rows are split into micro-batches of `bidir_micro_batch_size` rows (0 means
  `batch_size`), and the last one is padded.

**Model (`GPT.forward(idx, targets, pos, seg)`).**
- The mask is `seg_i == seg_j`, combined with `j <= i` for causal models, and is
  passed to SDPA as `attn_mask`.
- Without `seg` (as in `generate`), it falls back to plain `is_causal` SDPA.
- The loss is `cross_entropy(..., ignore_index=-1, reduction='sum')`.

**Loss normalization.**
- Each micro-batch's summed loss is scaled by `world_size / step_signals` before
  backward. The `world_size` factor cancels DDP's gradient averaging.
- The result is the mean loss per signal over the whole step, computed the same way
  for both modes.

**Eval.**
- `fixed_eval_batches` takes the first `eval_iters` causal batches of a fixed shuffle
  (`rng([data_seed, 1])`), the same documents at every eval.
- The reported loss is total loss sum ÷ total signals.
- In bidirectional mode, the eval batches are expanded exactly like training
  batches.
- An eval also runs at the final step.

**Resume.**
- The schedule maps `iter_num` to (epoch, step) deterministically, so a resumed run
  continues from the exact step it stopped at, mid-epoch included.
- The checkpoint also stores `epoch` and the cumulative `signals`, and both are
  restored.
- Limits:
  - Checkpoints are only written at evals, so steps after the last checkpoint are
    trained again, on the same data.
  - The resumed run must use the same data settings (`dataset`, `block_size`,
    `batch_size`, `num_epochs`, `data_seed`, and `gradient_accumulation_steps` ×
    number of GPUs). Nothing checks this.
  - The torch random state is not restored, which only matters with dropout above
    0.

## Files changed

| File | Change |
|---|---|
| `dataloader.py` (new) | `DocDataset`, greedy `pack_rows`, `Packing`, `causal_batch`, `bidir_microbatches`, `EpochSchedule`, `fixed_eval_batches` |
| `data/common.py` (new) | `write_doc_split` and `write_meta` |
| `data/{babylm10m,tinystories}/prepare.py` | No appended EOS; write in the new format |
| `data/notalovesong/{prepare,train_tokenizer}.py` | 100 one-sentence documents |
| `model.py` | New `forward` signature and segment masks; summed loss; `cutoff_idxs` removed; manual attention path uses the mask |
| `train.py` | New config (`num_epochs`, `bidir_micro_batch_size`, `data_seed`); `max_iters` derived; `vocab_size` from `meta.pkl`; new step loop, eval and logging; `get_batch` removed |
| `sample.py` | Ignores the new `meta.pkl`, which has no char vocabulary |
| `run_causal_vs_bidir.sh` (new) | Trains both models side by side, one device each, with identical settings |
| `CLAUDE.md`, `optimizations.md`, `.gitignore` | Docs updated; `*.npy` ignored |

New config keys:

| Key | Default | Meaning |
|---|---|---|
| `num_epochs` | 1 | Training length |
| `bidir_micro_batch_size` | 0 | Rows per bidirectional micro-batch (0 = `batch_size`) |
| `data_seed` | 1337 | Seed for the per-epoch shuffle and the eval subsets |

`max_iters` was removed as a config key.

Logged values, on stdout and in wandb:

| Key | Meaning |
|---|---|
| `epoch` | Fractional epoch |
| `signals` | Cumulative signals; identical for both modes |
| `compute_tokens` | Tokens forwarded per step |
| `micro_steps` | Micro-steps per step |
| `pad_frac/causal`, `pad_frac/bidir` | Padding fraction of each layout |
| `train/step_loss` | Training loss of the step |

## Verification

The check script is not committed. It ran on BabyLM with block_size 64.

- **Exactly once:** across all batches of two epochs, and through the step API split
  over 2 simulated ranks, every kept document appears exactly once per epoch. Signal
  totals and the epoch counter match.
- **Same signals:** for sampled batches, the multiset of (context, target) pairs is
  identical between the causal batch and its bidirectional expansion.
- **Packing equivalence:** with a 2-layer random model in float32, the packed loss
  sum equals the sum over documents (causal) or prefixes (bidirectional) each run
  alone with no packing.
  - Causal: 1964.4857 vs 1964.4855.
  - Bidirectional: 1952.6669 vs 1952.6666.
- **Training runs:**
  - notalovesong on CPU in both modes.
  - BabyLM on MPS with `compile=True` in both modes.
  - Per-step `signals` were identical between the modes (3,381 → 6,749 → 9,971 …).
  - The only recompile is the existing eval→train `grad_mode` switch.
- **Paired script:** `run_causal_vs_bidir.sh` was tested on CPU with notalovesong.
  Both runs ended at 2,400 signals, and with 2 layers their losses differed.

Review pass on 2026-12-03, with the fixes below applied:

- **One layer, real data:** on BabyLM (block_size 64, batch 4, 1 layer, CPU), causal
  and bidirectional runs give identical per-step losses and signal counts for
  11 steps, parameter updates included. With one layer both modes compute the same
  function, so this tests the whole path end to end: masks, positions, target
  placement, padding and loss normalization.
- **DDP:** a scratch copy of `train.py` with the CUDA device swapped for CPU ran on
  2 ranks over gloo, with gradient accumulation 2. Its final val loss matched a
  single process with the same accumulation exactly, in both modes (5.4640 causal,
  5.4794 bidirectional). The last step, where one rank has no batch and runs the
  padding row, completed without hanging.
- **Resume:** a 1-epoch run resumed to 3 epochs matched an uninterrupted 3-epoch run
  exactly (per-step losses, signals, final eval).
- **Run script:** stopping it with SIGTERM or Ctrl-C stops both trainings. The
  `cuda:N` mapping was checked with a stub `uv`.
- **Not verified:**
  - DDP as-is: the DDP branch of `train.py` hard-codes `cuda:{local_rank}`, so it
    only runs on a GPU machine.
  - The script on real GPUs.

Fixes from the review:

- **Resume `epoch`:** `train.py` reset `epoch` to 0.0 after loading the checkpoint.
  The first eval after a resume logged epoch 0 and re-saved the checkpoint with it.
  It is now restored.
- **Run script, GPU isolation:** a run on `cuda:1` still created a CUDA context on
  GPU 0, through `torch.cuda.is_bf16_supported()` and `pin_memory`. The script now
  maps `cuda:N` to `CUDA_VISIBLE_DEVICES=N` with `--device=cuda`, so each process
  only sees its own GPU. Other devices (cpu, mps, plain cuda) are passed through
  unchanged.
- **Run script, final summary:** with `set -e` and `pipefail`, the closing summary
  aborted if a run had failed before logging anything. It now always prints.

## Numbers

**Dataset statistics (block_size 512).**

| Dataset | Train docs | Dropped | Train signals | Val docs | Val signals |
|---|---|---|---|---|---|
| babylm10m | 883,284 | 304 | 14,303,595 | 220,822 (62 dropped) | 3,599,638 |
| tinystories | 2,119,719 | 70,176 (3.3%) | 433,000,905 | 21,990 (614 dropped) | 4,411,121 |

BabyLM documents are very short. The median is about 10 tokens, the 99th percentile
133, and the maximum 1411.

**Bidirectional expansion on BabyLM.** Measured in tokens forwarded per causal token:

| block_size | Factor |
|---|---|
| 128 | 14× |
| 256 | 21× |
| 512 | 27× |

**Planned run** (`run_causal_vs_bidir.sh`: babylm10m, batch 16, 4 layers, 4 heads,
n_embd 384, 3 epochs):
- 1,843 + 1,844 + 1,844 = 5,531 steps, about 7,760 signals per step.
- The bidirectional run averages 31 micro-batches per step (max 59 in a sample of
  30 steps).
- `warmup_iters` 300, about 5% of steps.
- The eval subset covers about 1M of the 3.6M val signals.

**Speed on MPS** (2 layers, batch 7):
- Causal: about 0.15 s per step.
- Bidirectional: about 5 s per step.
- Building the micro-batches on CPU takes about 17 ms per step (2 ms causal), so the
  bidirectional cost is GPU compute.

## Considerations and caveats

- **One layer makes the modes identical.**
  - With `n_layer = 1`, the output at the last position of a prefix only attends
    over the input embeddings. That is the same computation in causal and
    bidirectional mode, so their losses are identical step for step (observed on
    notalovesong).
  - The modes only differ with 2 or more layers. The run script uses 4.
- **Compare by signals, not wall-clock.** The bidirectional run is about 30× slower
  per step but sees the same signals. Compare the runs on the `signals` or `epoch`
  axis.
- **Bidirectional eval is expensive.** It is about 30× the forward passes of a causal
  eval. Lower `eval_iters` or raise `eval_interval` if evals dominate.
- **Wasted compute in the bidirectional path.** Two sources, both in
  `optimizations.md`:
  - The lm_head runs on all positions to keep shapes static, but only about 1 in
    10–20 positions is a target in bidirectional rows.
  - SDPA computes dense T × T attention even though most prefixes are tiny.
- **Padding.**
  - Greedy packing in random order leaves some padding at row ends.
  - Bidirectional rows add their own padding, plus the padded last micro-batch.
  - Both are logged.
- **Dropped documents.** The drop is negligible for BabyLM at 512 but 3.3% of
  TinyStories training stories. Raise `block_size` to keep them.
- **Same initial weights.** Both runs use `torch.manual_seed(1337)`, so they start
  from identical weights.
- **BabyLM tokenizer vocabulary.** `data/babylm10m/train_tokenizer.py` trains with
  `vocab_size=2**13`, but the existing `tokenizers/babylm10m` has 5,000 tokens.
  Retraining on another machine therefore gives a different vocabulary. Copy the
  existing tokenizer to stay comparable with local runs.
- **Literal special tokens.** A literal `<|endoftext|>` inside a document's text is
  encoded as the special token (id 0), the same as BOS/EOS. It is not expected in
  BabyLM, but it is not filtered.
- **No longer working.** The upstream datasets (openwebtext, shakespeare*) and their
  `config/` files don't use the new format and no longer work with `train.py`.
  `sample.py` and `GPT.generate()` are still upstream code: they use GPT-2 tiktoken
  and ignore bidirectional mode.
- **The GPU machine needs local files.** The tokenizers (`tokenizers/`, untracked)
  and the prepared data (gitignored) are not in git. Copy `tokenizers/babylm10m` or
  retrain it, then run `uv run python -m data.babylm10m.prepare` and `wandb login`.

## How to run

```sh
./run_causal_vs_bidir.sh                    # devices set at the top (cuda:0 / cuda:1)
CAUSAL_DEVICE=cuda:2 BIDIR_DEVICE=cuda:3 N_LAYER=6 ./run_causal_vs_bidir.sh  # overrides
./run_causal_vs_bidir_tinystories.sh        # TinyStories, MAX_ITERS=25000 (~0.37 epoch)
```

The script first trains the tokenizer (`data/<DATASET>/train_tokenizer.py`) if
`tokenizers/<DATASET>/tokenizer.json` is missing. It then tokenizes the dataset
(`python -m data.<DATASET>.prepare`) if a data file is missing or the tokenizer is newer
than `meta.pkl`.

TinyStories is capped with `max_iters` because its documents are long (median ~190
tokens). The bidirectional run needs ~118 micro-batches per step (BabyLM: ~29), so a full
epoch (68,410 steps at batch 16) would take roughly 36 h (A100) or 24 h (H100). 25,000
steps are ~160M signals, roughly 9-13 h for the bidirectional run. Every document is seen
at most once, and the lr decays to step `max_iters`.

Logs go to `out/<RUN_NAME>_{causal,bidir}/train.log`. With `WANDB_LOG=True` the runs
appear in wandb as `<RUN_NAME>_causal` and `<RUN_NAME>_bidir` in project `nanogpt`.
