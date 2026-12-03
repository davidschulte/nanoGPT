# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A research fork of Karpathy's nanoGPT. The upstream GPT-2 code is still here, but the fork adds a **bidirectional (non-causal) training mode** and a document-based data pipeline with sequence packing, used to compare causal vs bidirectional models on small datasets (BabyLM strict-small, TinyStories and a toy "notalovesong" dataset). Commits after `3adf61e` are fork-specific.

## Environment & commands

Uses `uv` (Python 3.12, deps in `pyproject.toml` / `uv.lock`). Prefix commands with `uv run`. There is no test suite.

```sh
uv run ruff check .          # lint (E, W, F, I, UP)
uv run ruff format .         # format: single quotes, line length 88

# data: train a custom BPE tokenizer, then tokenize into the document format
uv run python data/tinystories/train_tokenizer.py   # -> tokenizers/tinystories (vocab 5000)
uv run python -m data.tinystories.prepare
uv run python data/babylm10m/train_tokenizer.py     # -> tokenizers/babylm10m (script: vocab 2**13; existing tokenizer: 5000)
uv run python -m data.babylm10m.prepare
uv run python data/notalovesong/train_tokenizer.py  # -> tokenizers/notalovesong
uv run python -m data.notalovesong.prepare

# training (config: defaults in train.py, then config file, then --key=value overrides)
uv run python train.py --dataset=babylm10m --is_causal=True --num_epochs=1
uv run python train.py --dataset=notalovesong --device=cpu --compile=False --block_size=32

# causal vs bidirectional side by side, one GPU each (prepares missing tokenizer/data first)
./run_causal_vs_bidir.sh                 # BabyLM; settings at the top, env overrides
./run_causal_vs_bidir_tinystories.sh     # TinyStories, capped at MAX_ITERS=25000 (~0.37 epoch)
```

Run the tokenizer and prepare scripts from the repo root, because they load tokenizers by the relative path `tokenizers/<name>`. The prepare scripts must run as modules (`-m`) so they can import `data/common.py`. `.bin`, `.pt`, `.npy` and `.pkl` data files are gitignored or untracked.

## Configuration system

`configurator.py` is `exec`'d inside `train.py`, `sample.py` and `bench.py`. It overrides module-level globals: positional args are config files under `config/`, and `--key=value` args are parsed with `literal_eval` and must match the type of an existing global. There is no argparse. To add a hyperparameter, add a module-level global to the default block at the top of `train.py`. The defaults in `train.py` are often edited by hand between experiments (dataset, `is_causal`, model size, `wandb_run_name`), so check them before a run. The default `device` is `mps`.

## Data format

`data/common.py` writes, per split, `{split}.bin` (all documents' raw token ids concatenated, uint16, **no** BOS/EOS) and `{split}_offsets.npy` (int64 document boundaries, length num_docs + 1), plus `meta.pkl` (`vocab_size`, `bos_id`, `eos_id`). One dataset row is one document (BabyLM: one utterance). `train.py` takes `vocab_size` from `meta.pkl`. The upstream datasets (openwebtext, shakespeare*) and their `config/` files are not in this format and no longer work with `train.py`.

## Architecture: causal vs bidirectional

All of the data logic lives in `dataloader.py`.
- At load time each document is wrapped as `[BOS] s_1..s_n [EOS]`. Its inputs are `[BOS, s_1..s_n]` (m = n + 1 positions) and its targets are `[s_1..s_n, EOS]`, so it gives m signals. Documents with m > `block_size` are dropped when they are loaded (`DocDataset`).
- **Epochs:** `EpochSchedule` shuffles the kept documents each epoch with `rng([data_seed, 0, epoch])`. It packs them greedily into rows of `block_size` (a new row starts when a document doesn't fit) and groups the rows into causal batches of `batch_size` rows. One optimizer step uses `gradient_accumulation_steps` (total over ranks) consecutive causal batches. Rank r takes batches r, r + world_size, and so on. The last step of an epoch is partial, so every document is seen exactly once. `max_iters` and `lr_decay_iters` are derived from `num_epochs`; `--max_iters=N` (> 0) instead stops after N steps, with the lr decaying to step N.
- **Causal** (`causal_batch`): one forward per causal batch. `seg` (a segment id per position) and `pos` (restarting at 0 per document) give a per-document causal mask, so there is no attention across documents.
- **Bidirectional** (`bidir_microbatches`): the same documents are expanded into all their prefixes `[BOS, s_1..s_{k-1}]` for k = 1..m. Each prefix predicts the next token from its last position only. The prefixes are packed greedily into `block_size` rows with a block-diagonal mask (via `seg`) and split into micro-batches of `bidir_micro_batch_size` rows (0 means `batch_size`; the last one is padded). On BabyLM that is about 30× the compute of causal.
- So a causal step and the matching bidirectional step have **exactly the same targets**. The loss is the summed cross-entropy (`GPT.forward` returns a sum) divided by the number of signals in the whole step. It is multiplied by world_size because DDP averages gradients.
- `GPT.forward(idx, targets, pos, seg)`: the mask is `seg_i == seg_j` (and `j <= i` for causal), passed to SDPA as `attn_mask`. Without `seg` (as in `generate`) it falls back to plain `is_causal` SDPA. Padding uses target -1 and seg -1.
- Eval: `fixed_eval_batches` takes the first `eval_iters` causal batches of a fixed shuffle (`rng([data_seed, 1])`) for both train and val, giving loss per signal.
- Logged values: `epoch` (fractional), `signals` (cumulative, identical for causal and bidirectional), `compute_tokens`, `micro_steps`, `pad_frac/causal`, `pad_frac/bidir`.
- With `n_layer = 1`, causal and bidirectional compute the same function at the prediction position, so their losses are identical. The modes only differ with 2 or more layers.

## Known gaps

- `sample.py` and `GPT.generate()` are still upstream code (`sample.py` ignores the new `meta.pkl`). They don't load the HF tokenizers in `tokenizers/` (they fall back to `tiktoken` GPT-2), and they ignore bidirectional mode.
- `results/` holds hand-exported wandb summaries and samples from the TinyStories causal vs bidirectional comparison (`tiny_causal_5`, `tiny_bidir_5`).
