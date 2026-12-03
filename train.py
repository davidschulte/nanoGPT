"""
This training script can be run both on a single gpu in debug mode,
and also in a larger training run with distributed data parallel (ddp).

To run on a single GPU, example:
$ python train.py --batch_size=32 --compile=False

To run with DDP on 4 gpus on 1 node, example:
$ torchrun --standalone --nproc_per_node=4 train.py

To run with DDP on 4 gpus across 2 nodes, example:
- Run on the first (master) node with example IP 123.456.123.456:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456 --master_port=1234 train.py
- Run on the worker node:
$ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456 --master_port=1234 train.py
(If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)
"""

import math
import os
import time
from contextlib import nullcontext

import torch
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from dataloader import (
    DocDataset,
    EpochSchedule,
    bidir_microbatches,
    causal_batch,
    fixed_eval_batches,
    num_positions,
    num_signals,
)
from model import GPT, GPTConfig

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
is_causal = False
out_dir = 'out'
eval_interval = 500
log_interval = 1
eval_iters = 128  # number of fixed causal batches per split used for eval
# eval splits: meta.pkl's eval_splits (default ['val']); the first one picks the best
# checkpoint. 'train' is always evaluated as well
eval_only = False  # if True, script exits right after the first eval
always_save_checkpoint = True  # if True, always save a checkpoint after each eval
init_from = 'scratch'  # 'scratch' or 'resume' or 'gpt2*'
# wandb logging
wandb_log = False  # disabled by default
wandb_project = 'nanogpt'
wandb_run_name = 'tiny_causal_5'  # 'run' + str(time.time())
# data (vocab_size is read from data/<dataset>/meta.pkl)
dataset = 'tinystories'
gradient_accumulation_steps = 1  # used to simulate larger batch sizes
block_size = 512  # row length; documents with more than block_size inputs are dropped
batch_size = 7  # causal rows per micro-step (packed documents)
# rows per bidirectional micro-batch (0 = same as batch_size)
bidir_micro_batch_size = 0
num_epochs = 1  # training length; max_iters is derived from it
# > 0: stop after this many steps (part of the epochs; the lr decays to this step)
max_iters = 0
data_seed = 1337  # seed for the per-epoch document shuffle and the eval subsets
# model
n_layer = 1
n_head = 1
# batch size 16!!!
n_embd = 384
dropout = 0.0  # for pretraining 0 is good, for finetuning try 0.1+
bias = False  # do we use bias inside LayerNorm and Linear layers?
# adamw optimizer
learning_rate = 6e-4  # max learning rate
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0  # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True  # whether to decay the learning rate
warmup_iters = 2000  # how many steps to warm up for
# lr decays until the end of training (lr_decay_iters = max_iters, derived below)
min_lr = 6e-5  # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = 'nccl'  # 'nccl', 'gloo', etc.
# system
device = (
    'mps'  # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks
)
dtype = (
    'bfloat16'
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else 'float16'
)  # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
compile = True  # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------
config_keys = [
    k
    for k, v in globals().items()
    if not k.startswith('_') and isinstance(v, (int, float, bool, str))
]
exec(open('configurator.py').read())  # overrides from command line or config file
config = {k: globals()[k] for k in config_keys}  # will be useful for logging
if bidir_micro_batch_size == 0:
    bidir_micro_batch_size = batch_size
config['bidir_micro_batch_size'] = bidir_micro_batch_size
# -----------------------------------------------------------------------------

# various inits, derived attributes, I/O setup
ddp = int(os.environ.get('RANK', -1)) != -1  # is this a ddp run?
if ddp:
    init_process_group(backend=backend)
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0  # this process will do logging, checkpointing etc.
    seed_offset = ddp_rank  # each process gets a different seed
    # world_size number of processes will be training simultaneously, so we can scale
    # down the desired gradient accumulation iterations per process proportionally
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    # if not ddp, we are running on a single gpu, and one process
    master_process = True
    seed_offset = 0
    ddp_rank = 0
    ddp_world_size = 1

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True  # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True  # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu'  # for later use in torch.autocast
# note: float16 data type will automatically use a GradScaler
ptdtype = {
    'float32': torch.float32,
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
}[dtype]
ctx = (
    nullcontext()
    if device_type == 'cpu'
    else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
)

# data: documents packed into rows, see dataloader.py
data_dir = os.path.join('data', dataset)
train_ds = DocDataset(data_dir, 'train', block_size)
eval_dss = {
    split: DocDataset(data_dir, split, block_size) for split in train_ds.eval_splits
}
best_split = train_ds.eval_splits[0]  # its loss selects the best checkpoint
schedule = EpochSchedule(
    train_ds,
    batch_size,
    gradient_accumulation_steps * ddp_world_size,  # causal batches per step
    num_epochs,
    data_seed,
)
if max_iters <= 0 or max_iters > schedule.max_iters:
    max_iters = schedule.max_iters
lr_decay_iters = max_iters
config['max_iters'] = max_iters
eval_sets = {
    split: (ds, fixed_eval_batches(ds, batch_size, eval_iters, data_seed))
    for split, ds in [('train', train_ds), *eval_dss.items()]
}
if master_process:
    print(train_ds.describe('train'))
    for split, ds in eval_dss.items():
        print(ds.describe(split))
    spe = schedule.steps_per_epoch
    spe_str = str(spe) if len(spe) <= 10 else f'{min(spe)}-{max(spe)}'
    print(
        f'{num_epochs} epoch(s), steps per epoch {spe_str}, '
        f'max_iters {max_iters} ({max_iters / schedule.max_iters:.3f} of all epochs)'
    )


def microbatches(ds, batches):
    """Model inputs for a list of causal batches (each a list of rows of doc ids):
    one micro-batch per causal batch, or the bidirectional expansion of each.
    Returns the list of (idx, targets, pos, seg) numpy arrays and the number of
    real (non-padding) positions."""
    mbs, n_real = [], 0
    for rows in batches:
        if is_causal:
            arrays, r = causal_batch(ds, rows, batch_size)
            mbs.append(arrays)
        else:
            arrays, r = bidir_microbatches(ds, rows, bidir_micro_batch_size)
            mbs.extend(arrays)
        n_real += r
    return mbs, n_real


def to_device(arrays):
    tensors = [torch.from_numpy(a) for a in arrays]
    if device_type == 'cuda':
        # pin arrays, which allows us to move them to GPU asynchronously
        return [t.pin_memory().to(device, non_blocking=True) for t in tensors]
    return [t.to(device) for t in tensors]


# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9
total_signals = 0  # cumulative number of trained target tokens
epoch = 0.0  # fractional epoch after the last completed step

# model init
model_args = dict(
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    block_size=block_size,
    bias=bias,
    vocab_size=None,
    dropout=dropout,
    is_causal=is_causal,
)  # start with model_args from command line
if init_from == 'scratch':
    # init a new model from scratch
    print('Initializing a new model from scratch')
    model_args['vocab_size'] = train_ds.vocab_size
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == 'resume':
    print(f'Resuming training from {out_dir}')
    # resume training from a checkpoint.
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = checkpoint_model_args[k]
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    total_signals = checkpoint.get('signals', 0)
    epoch = checkpoint.get('epoch', 0.0)
elif init_from.startswith('gpt2'):
    print(f'Initializing from OpenAI GPT-2 weights: {init_from}')
    # initialize from OpenAI GPT-2 weights
    override_args = dict(dropout=dropout)
    model = GPT.from_pretrained(init_from, override_args)
    # read off the created config params, so we can store them into checkpoint correctly
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
# crop down the model block size if desired, using model surgery
if block_size < model.config.block_size:
    model.crop_block_size(block_size)
    model_args['block_size'] = (
        block_size  # so that the checkpoint will have the right value
    )
model.to(device)

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))

# optimizer
optimizer = model.configure_optimizers(
    weight_decay, learning_rate, (beta1, beta2), device_type
)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None  # free up memory

# compile the model
if compile:
    print('compiling the model... (takes a ~minute)')
    unoptimized_model = model
    model = torch.compile(model)  # requires PyTorch 2.0

# wrap model into DDP container
if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])


# loss and accuracy (argmax == target) per signal on fixed subsets of every eval split
# (same documents at every eval). For answer-only datasets that is answer accuracy.
@torch.no_grad()
def estimate_loss():
    losses, accs = {}, {}
    model.eval()
    for split, (ds, batches) in eval_sets.items():
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        signals = 0
        for rows in batches:
            mbs, _ = microbatches(ds, [rows])
            for arrays in mbs:
                X, Y, P, S = to_device(arrays)
                with ctx:
                    logits, loss = model(X, Y, pos=P, seg=S)
                loss_sum += loss.float()
                correct += ((logits.argmax(-1) == Y) & (Y != -1)).sum()
            signals += num_signals(ds, rows)
        losses[split] = loss_sum.item() / max(signals, 1)
        accs[split] = correct.item() / max(signals, 1)
    model.train()
    return losses, accs


# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)


# logging
if wandb_log and master_process:
    import wandb

    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# training loop
t0 = time.time()
local_iter_num = 0  # number of iterations in the lifetime of this process
raw_model = model.module if ddp else model  # unwrap DDP container if needed
running_mfu = -1.0
while True:
    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if (iter_num % eval_interval == 0 or iter_num == max_iters) and master_process:
        losses, accs = estimate_loss()
        print(
            f'step {iter_num}: '
            + ', '.join(
                f'{split} loss {losses[split]:.4f} acc {accs[split]:.4f}'
                for split in losses
            )
        )
        if wandb_log:
            wandb.log(
                {
                    'iter': iter_num,
                    'epoch': epoch,
                    'signals': total_signals,
                    **{f'{split}/loss': v for split, v in losses.items()},
                    **{f'{split}/acc': v for split, v in accs.items()},
                    'lr': lr,
                    'mfu': running_mfu * 100,  # convert to percentage
                }
            )
        if losses[best_split] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses[best_split]
            if iter_num > 0:
                checkpoint = {
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'model_args': model_args,
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config,
                    'epoch': epoch,
                    'signals': total_signals,
                }
                print(f'saving checkpoint to {out_dir}')
                torch.save(checkpoint, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break
    if iter_num >= max_iters:
        break

    # this rank's causal batches of this step; the loss is normalized by the number of
    # signals in the whole step (all micro-steps and ranks), same for causal and bidir
    batches, step_signals, epoch = schedule.step(iter_num, ddp_rank, ddp_world_size)
    local_signals = sum(num_signals(train_ds, rows) for rows in batches)
    local_positions = sum(num_positions(train_ds, rows) for rows in batches)
    if not batches:  # last step of an epoch: keep DDP collectives in sync
        batches = [[]]
    mbs, n_real = microbatches(train_ds, batches)
    n_rows = sum(arrays[0].shape[0] for arrays in mbs)

    # forward backward update, with gradient accumulation over the micro-batches
    # and using the GradScaler if data type is float16
    loss_sum = torch.zeros((), device=device)
    for micro_step, arrays in enumerate(mbs):
        if ddp:
            # in DDP training we only need to sync gradients at the last micro step.
            # the official way to do this is with model.no_sync() context manager, but
            # I really dislike that this bloats the code and forces us to repeat code
            # looking at the source of that context manager, it just toggles this variable
            model.require_backward_grad_sync = micro_step == len(mbs) - 1
        X, Y, P, S = to_device(arrays)
        with ctx:
            _, loss = model(X, Y, pos=P, seg=S)
        loss_sum += loss.detach().float()
        # DDP averages gradients over ranks, so scale by world size
        loss = loss * ddp_world_size / step_signals
        # backward pass, with gradient scaling if training in fp16
        scaler.scale(loss).backward()
    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)
    total_signals += step_signals

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # loss per signal on this rank. note: this is a CPU-GPU sync point
        lossf = loss_sum.item() / max(local_signals, 1)
        if local_iter_num >= 5:  # let the training loop settle a bit
            mfu = raw_model.estimate_mfu(n_rows, dt)
            running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
        causal_positions = len(batches) * batch_size * block_size
        stats = {
            'epoch': epoch,
            'signals': total_signals,
            'compute_tokens': n_rows * block_size,
            'micro_steps': len(mbs),
            # padding of the causal layout of these documents
            'pad_frac/causal': 1 - local_positions / causal_positions,
        }
        if not is_causal:
            stats['pad_frac/bidir'] = 1 - n_real / (n_rows * block_size)
        print(
            f'iter {iter_num}: loss {lossf:.4f}, time {dt * 1000:.2f}ms, '
            f'mfu {running_mfu * 100:.2f}%, epoch {epoch:.3f}, '
            f'signals {total_signals:,}, micro-steps {len(mbs)}, '
            f'compute tokens {n_rows * block_size:,}, '
            + ', '.join(f'{k} {v:.3f}' for k, v in stats.items() if 'pad' in k)
        )
        if wandb_log:
            wandb.log({'iter': iter_num, 'train/step_loss': lossf, 'lr': lr, **stats})
    iter_num += 1
    local_iter_num += 1

if ddp:
    destroy_process_group()
