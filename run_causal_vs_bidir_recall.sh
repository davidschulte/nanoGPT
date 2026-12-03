#!/usr/bin/env bash
# Causal vs bidirectional on the synthetic recall task, one device each (see
# run_causal_vs_bidir.sh, which also builds the tokenizer and tokenizes the data if
# that is not done yet).
#
# Only the answer (the token after '=') is trained on (meta target='last'), so each
# document is one row segment in both modes: the bidirectional run costs the same as
# the causal one, and both are cheap. Logged per split: loss and answer accuracy
# ({split}/acc) for train, val (2,000 lines held out from train.txt) and
# test_len{4,8,16,24}. Train has 1-16 pairs, so test_len24 is an out-of-distribution
# length test (its position embeddings are never trained).
#
# 48,000 train documents in rows of 64 positions, batch 32: 570 steps per epoch.
# Long run by default: recall usually sits on a plateau (the models predict the most
# frequent value of the line) and then jumps once the lookup is learned, which can take
# very long. NUM_EPOCHS=10000 is ~5.7M steps, meant to be stopped by hand (Ctrl-C; a
# checkpoint is saved at every eval). The cosine lr decays over all of it, so for the
# first ~20% of the run the lr stays within ~10% of LEARNING_RATE. For a run that
# decays fully, set NUM_EPOCHS (or MAX_ITERS) to the length you want.
#
# Usage (from anywhere):  ./run_causal_vs_bidir_recall.sh
# Every variable can be overridden from the environment, e.g.
#   CAUSAL_DEVICE=cuda:2 BIDIR_DEVICE=cuda:3 NUM_EPOCHS=100 ./run_causal_vs_bidir_recall.sh

set -euo pipefail
cd "$(dirname "$0")"

export CAUSAL_DEVICE=${CAUSAL_DEVICE:-cuda:0}
export BIDIR_DEVICE=${BIDIR_DEVICE:-cuda:1}
export RUN_NAME=${RUN_NAME:-recall_l2h4}

export DATASET=recall
export NUM_EPOCHS=${NUM_EPOCHS:-10000}
export MAX_ITERS=${MAX_ITERS:-0}
export BLOCK_SIZE=${BLOCK_SIZE:-64}  # >= 51 so that test_len24 is kept
export BATCH_SIZE=${BATCH_SIZE:-32}
export N_LAYER=${N_LAYER:-2}  # >= 2, or causal and bidir compute the same function
export N_HEAD=${N_HEAD:-4}
export N_EMBD=${N_EMBD:-128}
export DROPOUT=${DROPOUT:-0.0}
export LEARNING_RATE=${LEARNING_RATE:-1e-3}
export MIN_LR=${MIN_LR:-1e-4}
export WARMUP_ITERS=${WARMUP_ITERS:-200}
export EVAL_INTERVAL=${EVAL_INTERVAL:-1000}
# 128 batches cover all of val (~24 batches) and the test sets; train uses ~10,000 docs
export EVAL_ITERS=${EVAL_ITERS:-128}
export LOG_INTERVAL=${LOG_INTERVAL:-100}  # train-loss print / wandb log every N steps

exec ./run_causal_vs_bidir.sh
