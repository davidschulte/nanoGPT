#!/usr/bin/env bash
# Causal vs bidirectional on TinyStories, one device each (see run_causal_vs_bidir.sh,
# which also trains the tokenizer and tokenizes the data if that is not done yet).
#
# TinyStories documents are long (median ~190 tokens), so the bidirectional run needs
# ~118 micro-batches per step (BabyLM: ~29), i.e. ~120x the tokens of the causal run.
# One full epoch (68,410 steps at batch 16) would take roughly 36 h on an A100 or
# 24 h on an H100 for the bidirectional run. So the runs stop after MAX_ITERS steps
# (part of an epoch: every document is seen at most once), with the lr decaying to it.
# 25,000 steps = ~0.37 epoch, ~160M signals: roughly 9 h (H100) to 13 h (A100) for
# the bidirectional run (rough estimates), ~10 min for causal.
#
# Usage (from anywhere):  ./run_causal_vs_bidir_tinystories.sh
# Every variable can be overridden from the environment, e.g.
#   CAUSAL_DEVICE=cuda:2 BIDIR_DEVICE=cuda:3 MAX_ITERS=15000 ./run_causal_vs_bidir_tinystories.sh

set -euo pipefail
cd "$(dirname "$0")"

export CAUSAL_DEVICE=${CAUSAL_DEVICE:-cuda:0}
export BIDIR_DEVICE=${BIDIR_DEVICE:-cuda:1}
export RUN_NAME=${RUN_NAME:-tinystories_l4h4}

export DATASET=tinystories
export NUM_EPOCHS=${NUM_EPOCHS:-1}
export MAX_ITERS=${MAX_ITERS:-25000}  # 0 = the full epoch(s)
export BLOCK_SIZE=${BLOCK_SIZE:-512}  # stories with > 512 inputs (~3%) are dropped
export BATCH_SIZE=${BATCH_SIZE:-16}
export N_LAYER=${N_LAYER:-4}
export N_HEAD=${N_HEAD:-4}
export N_EMBD=${N_EMBD:-384}
export DROPOUT=${DROPOUT:-0.0}  # < 1 epoch, no overfitting
export WARMUP_ITERS=${WARMUP_ITERS:-1000}  # ~4% of 25,000 steps
# bidirectional eval expands every eval batch too (~118 micro-batches each):
# 64 batches (~400k signals per split) every 1000 steps keeps eval to ~5% of the time
export EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
export EVAL_ITERS=${EVAL_ITERS:-64}

exec ./run_causal_vs_bidir.sh
