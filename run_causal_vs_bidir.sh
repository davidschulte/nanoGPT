#!/usr/bin/env bash
# Train a causal and a bidirectional model side by side, one device each.
#
# Both runs get identical data settings (dataset, block_size, batch_size,
# gradient_accumulation_steps, num_epochs, data_seed) and identical model/optimizer
# settings, so they see the same documents in the same order and exactly the same
# learning signals in every step (the bidirectional run just needs more compute per
# step). The only differences are is_causal, device, out_dir and wandb_run_name.
#
# If the dataset's tokenizer (tokenizers/<DATASET>) or token files (data/<DATASET>/)
# are missing, they are created first (data/<DATASET>/train_tokenizer.py and
# data/<DATASET>/prepare.py).
#
# Usage (from anywhere):  ./run_causal_vs_bidir.sh
# Other datasets: see run_causal_vs_bidir_tinystories.sh
# Every variable below can also be overridden from the environment, e.g.
#   CAUSAL_DEVICE=cuda:2 BIDIR_DEVICE=cuda:3 ./run_causal_vs_bidir.sh
# Logs: <out_dir>/train.log of each run (follow with tail -f).

set -euo pipefail
cd "$(dirname "$0")"

# ---- devices -----------------------------------------------------------------------
CAUSAL_DEVICE=${CAUSAL_DEVICE:-cuda:0}
BIDIR_DEVICE=${BIDIR_DEVICE:-cuda:1}

# ---- run naming / logging ----------------------------------------------------------
RUN_NAME=${RUN_NAME:-babylm_l4h4}  # runs are named ${RUN_NAME}_causal / ${RUN_NAME}_bidir
OUT_ROOT=${OUT_ROOT:-out}
WANDB_LOG=${WANDB_LOG:-True}
WANDB_PROJECT=${WANDB_PROJECT:-nanogpt}

# ---- shared settings (identical for both runs) -------------------------------------
DATASET=${DATASET:-babylm10m}
NUM_EPOCHS=${NUM_EPOCHS:-3}
MAX_ITERS=${MAX_ITERS:-0}  # > 0: stop after this many steps (lr decays to it)
DATA_SEED=${DATA_SEED:-1337}
BLOCK_SIZE=${BLOCK_SIZE:-512}
BATCH_SIZE=${BATCH_SIZE:-16}  # causal rows per micro-step (bidir: expanded)
GRAD_ACCUM=${GRAD_ACCUM:-1}
BIDIR_MICRO_BATCH_SIZE=${BIDIR_MICRO_BATCH_SIZE:-0}  # 0 = same as BATCH_SIZE
# note: with N_LAYER=1 causal and bidirectional compute the same function at the
# prediction position, so their losses are identical; use >= 2 layers to compare.
N_LAYER=${N_LAYER:-4}
N_HEAD=${N_HEAD:-4}
N_EMBD=${N_EMBD:-384}
DROPOUT=${DROPOUT:-0.0}
LEARNING_RATE=${LEARNING_RATE:-6e-4}
MIN_LR=${MIN_LR:-6e-5}
WARMUP_ITERS=${WARMUP_ITERS:-300}  # ~5% of 5,531 steps (3 epochs)
EVAL_INTERVAL=${EVAL_INTERVAL:-500}
EVAL_ITERS=${EVAL_ITERS:-128}
LOG_INTERVAL=${LOG_INTERVAL:-1}  # steps between train-loss prints / wandb logs
COMPILE=${COMPILE:-True}
# ------------------------------------------------------------------------------------

COMMON_ARGS=(
    --dataset="$DATASET"
    --num_epochs="$NUM_EPOCHS"
    --max_iters="$MAX_ITERS"
    --data_seed="$DATA_SEED"
    --block_size="$BLOCK_SIZE"
    --batch_size="$BATCH_SIZE"
    --gradient_accumulation_steps="$GRAD_ACCUM"
    --bidir_micro_batch_size="$BIDIR_MICRO_BATCH_SIZE"
    --n_layer="$N_LAYER"
    --n_head="$N_HEAD"
    --n_embd="$N_EMBD"
    --dropout="$DROPOUT"
    --learning_rate="$LEARNING_RATE"
    --min_lr="$MIN_LR"
    --warmup_iters="$WARMUP_ITERS"
    --eval_interval="$EVAL_INTERVAL"
    --eval_iters="$EVAL_ITERS"
    --log_interval="$LOG_INTERVAL"
    --compile="$COMPILE"
    --init_from=scratch
    --wandb_log="$WANDB_LOG"
    --wandb_project="$WANDB_PROJECT"
)

# ---- data: train the tokenizer and tokenize the dataset if not done yet ----------
prepare_data() {
    local data_dir="data/$DATASET" tok="tokenizers/$DATASET/tokenizer.json" redo=0 f
    if [[ ! -f $tok ]]; then
        echo "training tokenizer -> tokenizers/$DATASET" >&2
        uv run python "data/$DATASET/train_tokenizer.py"
    fi
    for f in meta.pkl train.bin train_offsets.npy val.bin val_offsets.npy; do
        [[ -f $data_dir/$f ]] || redo=1
    done
    # token files made with an older tokenizer must be redone
    [[ $tok -nt $data_dir/meta.pkl ]] && redo=1
    if (( redo )); then
        echo "tokenizing $DATASET -> $data_dir" >&2
        uv run python -m "data.$DATASET.prepare"
    fi
}
prepare_data

launch() {  # launch <name> <is_causal> <device>
    local name="${RUN_NAME}_$1" out_dir="$OUT_ROOT/${RUN_NAME}_$1" device="$3"
    local env_vars=()
    # cuda:N -> only expose GPU N to the process (as 'cuda'), so it never creates a
    # CUDA context on, or allocates memory from, the other run's GPU
    if [[ $device =~ ^cuda:([0-9]+)$ ]]; then
        env_vars=("CUDA_VISIBLE_DEVICES=${BASH_REMATCH[1]}")
        device=cuda
    fi
    mkdir -p "$out_dir"
    echo "starting $name on $3 (log: $out_dir/train.log)" >&2
    env ${env_vars[@]+"${env_vars[@]}"} uv run python -u train.py "${COMMON_ARGS[@]}" \
        --is_causal="$2" --device="$device" \
        --out_dir="$out_dir" --wandb_run_name="$name" \
        > "$out_dir/train.log" 2>&1 &
    LAUNCHED_PID=$!
}

launch causal True "$CAUSAL_DEVICE"
causal_pid=$LAUNCHED_PID
launch bidir False "$BIDIR_DEVICE"
bidir_pid=$LAUNCHED_PID

# stop both runs on Ctrl-C
trap 'kill $causal_pid $bidir_pid 2>/dev/null; exit 130' INT TERM

status=0
wait $causal_pid || { echo "causal run failed (exit $?)" >&2; status=1; }
wait $bidir_pid || { echo "bidir run failed (exit $?)" >&2; status=1; }

# sanity check: both runs must have trained on the same number of signals
for run in causal bidir; do
    log="$OUT_ROOT/${RUN_NAME}_$run/train.log"
    echo "$run: $(grep '^iter ' "$log" | tail -n 1 | grep -o 'signals [0-9,]*' || true)" >&2
    grep '^step ' "$log" | tail -n 1 >&2 || true
done
exit $status
