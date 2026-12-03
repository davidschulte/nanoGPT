"""Document-based data loading with sequence packing.

A document with raw tokens s_1..s_n is wrapped as [BOS, s_1, .., s_n, EOS]. Its inputs
are [BOS, s_1, .., s_n] (m = n + 1 positions) and its targets [s_1, .., s_n, EOS], so
every document yields exactly m learning signals. Documents with m > block_size are
dropped at load time.

Causal: documents are greedily packed (in shuffled order) into rows of block_size; the
model gets per-document causal masks via `seg` (segment id per position) and positions
that restart at 0 for every document.

Bidirectional: the *same* documents are expanded into all their prefixes
[BOS, s_1, .., s_{k-1}] (k = 1..m), each predicting the next token from its last
position only. The prefixes are greedily packed into rows of block_size with a
block-diagonal mask (again via `seg`), and the rows are split into fixed-size
micro-batches. A causal batch and its bidirectional expansion therefore contain exactly
the same set of targets.

Answer-only datasets (meta target='last', e.g. the recall task): a document
s_1..s_n has no BOS/EOS; its inputs are s_1..s_{n-1} (m = n - 1 positions) and only the
last position is supervised, with target s_n (one signal per document). In general the
supervised input positions of a document are t0..m-1 (t0 = 0 for 'all', m - 1 for
'last'), and the bidirectional expansion only contains the prefixes ending there, so
for 'last' the causal and bidirectional rows have the same layout.

All arrays use target -1 and seg -1 for padding.
"""

import functools
import os
import pickle

import numpy as np


class DocDataset:
    def __init__(self, data_dir, split, block_size):
        self.tokens = np.memmap(
            os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r'
        )
        self.offsets = np.load(os.path.join(data_dir, f'{split}_offsets.npy'))
        assert self.offsets[-1] == len(self.tokens)
        with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as f:
            meta = pickle.load(f)
        self.vocab_size = meta['vocab_size']
        self.bos_id = meta['bos_id']
        self.eos_id = meta['eos_id']
        self.pad_id = meta.get('pad_id', self.eos_id)
        self.target = meta.get('target', 'all')
        self.eval_splits = meta.get('eval_splits', ['val'])
        self.block_size = block_size

        doc_lens = np.diff(self.offsets)
        if self.target == 'all':
            # input positions: BOS + tokens, every position is supervised
            self.input_lens = doc_lens + 1
            self.signals = self.input_lens
        elif self.target == 'last':
            # input positions: all tokens but the last, only the last one supervised
            assert doc_lens.min() >= 2, 'answer-only documents need >= 2 tokens'
            self.input_lens = doc_lens - 1
            self.signals = np.ones_like(self.input_lens)
        else:
            raise ValueError(f'unknown target {self.target!r}')
        self.kept = np.flatnonzero(self.input_lens <= block_size)
        self.num_docs = len(self.input_lens)
        self.num_dropped = self.num_docs - len(self.kept)

    def doc(self, i):
        """Full document as int64 array of length m + 1 (inputs doc[:-1], targets
        doc[1:]): [BOS, s_1, .., s_n, EOS] for target 'all', s_1..s_n for 'last'."""
        tokens = self.tokens[self.offsets[i] : self.offsets[i + 1]]
        if self.target == 'last':
            return tokens.astype(np.int64)
        out = np.empty(self.input_lens[i] + 1, dtype=np.int64)
        out[0] = self.bos_id
        out[1:-1] = tokens
        out[-1] = self.eos_id
        return out

    def first_target(self, m):
        """t0: first supervised input position of a document with m inputs."""
        return m - 1 if self.target == 'last' else 0

    def describe(self, split):
        return (
            f'{split}: {self.num_docs:,} docs, kept {len(self.kept):,}, dropped '
            f'{self.num_dropped:,} longer than block_size={self.block_size}; '
            f'{int(self.input_lens[self.kept].sum()):,} positions, '
            f'{int(self.signals[self.kept].sum()):,} signals (target={self.target})'
        )


def pack_rows(lens, block_size):
    """Greedy packing: returns row boundaries into `lens` (length num_rows + 1)."""
    bounds = [0]
    used = 0
    for i, n in enumerate(lens):
        if used + n > block_size:
            bounds.append(i)
            used = 0
        used += n
    if len(lens) > 0:
        bounds.append(len(lens))
    return np.asarray(bounds, dtype=np.int64)


class Packing:
    """Documents in `order`, greedily packed into rows, rows grouped into batches."""

    def __init__(self, ds, order, batch_size):
        self.ds = ds
        self.order = order
        self.batch_size = batch_size
        self.row_bounds = pack_rows(ds.input_lens[order].tolist(), ds.block_size)
        self.num_rows = len(self.row_bounds) - 1
        self.num_batches = -(-self.num_rows // batch_size)

    def batch(self, b):
        """Causal batch b as a list of rows, each row an array of doc ids."""
        r0 = b * self.batch_size
        r1 = min(r0 + self.batch_size, self.num_rows)
        return [
            self.order[self.row_bounds[r] : self.row_bounds[r + 1]]
            for r in range(r0, r1)
        ]


def _empty(n_rows, block_size, pad_id):
    idx = np.full((n_rows, block_size), pad_id, dtype=np.int64)
    targets = np.full((n_rows, block_size), -1, dtype=np.int64)
    pos = np.zeros((n_rows, block_size), dtype=np.int64)
    seg = np.full((n_rows, block_size), -1, dtype=np.int64)
    return idx, targets, pos, seg


def num_signals(ds, rows):
    return int(sum(ds.signals[row].sum() for row in rows))


def num_positions(ds, rows):
    return int(sum(ds.input_lens[row].sum() for row in rows))


def causal_batch(ds, rows, batch_size):
    """Arrays (idx, targets, pos, seg) of shape (batch_size, block_size) plus the
    number of real (non-padding) positions. Missing rows are all padding."""
    T = ds.block_size
    idx, targets, pos, seg = _empty(batch_size, T, ds.pad_id)
    ar = np.arange(T)
    n_real = 0
    for r, row in enumerate(rows):
        p = 0
        for j, d in enumerate(row):
            doc = ds.doc(d)
            m = len(doc) - 1
            t0 = ds.first_target(m)
            idx[r, p : p + m] = doc[:-1]
            targets[r, p + t0 : p + m] = doc[t0 + 1 :]
            pos[r, p : p + m] = ar[:m]
            seg[r, p : p + m] = j
            p += m
        n_real += p
    return (idx, targets, pos, seg), n_real


def bidir_microbatches(ds, rows, mb_rows):
    """Expand the documents of a causal batch into all prefixes (ending at a supervised
    position), pack them into rows and split into micro-batches of mb_rows rows (last
    one padded with empty rows). Returns a list of (idx, targets, pos, seg) and the
    number of real positions."""
    T = ds.block_size
    # (doc, k): prefix doc[:k] predicting doc[k], for k = t0 + 1..m
    docs = [ds.doc(d) for row in rows for d in row]
    ks = [range(ds.first_target(len(doc) - 1) + 1, len(doc)) for doc in docs]
    chunk_lens = [k for doc_ks in ks for k in doc_ks]
    bounds = pack_rows(chunk_lens, T)
    n_rows = len(bounds) - 1
    n_rows_padded = max(1, -(-n_rows // mb_rows)) * mb_rows

    idx, targets, pos, seg = _empty(n_rows_padded, T, ds.pad_id)
    ar = np.arange(T)
    row, p, c, i = 0, 0, 0, 0  # current row, position in row, chunk in row, chunk
    for doc, doc_ks in zip(docs, ks):
        for k in doc_ks:
            if i == bounds[row + 1]:
                row, p, c = row + 1, 0, 0
            idx[row, p : p + k] = doc[:k]
            targets[row, p + k - 1] = doc[k]
            pos[row, p : p + k] = ar[:k]
            seg[row, p : p + k] = c
            p, c, i = p + k, c + 1, i + 1
    n_real = int(sum(chunk_lens))

    mbs = [
        (
            idx[s : s + mb_rows],
            targets[s : s + mb_rows],
            pos[s : s + mb_rows],
            seg[s : s + mb_rows],
        )
        for s in range(0, n_rows_padded, mb_rows)
    ]
    return mbs, n_real


class EpochSchedule:
    """Deterministic epoch-wise shuffling and packing of the training documents.

    One optimizer step consumes `batches_per_step` consecutive causal batches
    (gradient_accumulation_steps x world_size); rank r gets batches r, r + world_size,
    ... of each step. Every rank computes the same packing, so each knows the global
    number of signals per step."""

    def __init__(self, ds, batch_size, batches_per_step, num_epochs, seed):
        self.ds = ds
        self.batch_size = batch_size
        self.batches_per_step = batches_per_step
        self.num_epochs = num_epochs
        self.seed = seed
        self.steps_per_epoch = [
            -(-self.packing(e).num_batches // batches_per_step)
            for e in range(num_epochs)
        ]
        # first global step of each epoch (and the total at the end)
        self.epoch_starts = np.concatenate([[0], np.cumsum(self.steps_per_epoch)])
        self.max_iters = int(self.epoch_starts[-1])

    @functools.lru_cache(maxsize=2)
    def packing(self, epoch):
        rng = np.random.default_rng([self.seed, 0, epoch])
        return Packing(self.ds, rng.permutation(self.ds.kept), self.batch_size)

    def locate(self, iter_num):
        """(epoch, step within epoch) of global step iter_num."""
        if not 0 <= iter_num < self.max_iters:
            raise IndexError('iter_num beyond the last epoch')
        epoch = int(np.searchsorted(self.epoch_starts, iter_num, side='right')) - 1
        return epoch, iter_num - int(self.epoch_starts[epoch])

    def step(self, iter_num, rank, world_size):
        """Returns (rank's causal batches, global signals, fractional epoch)."""
        epoch, s = self.locate(iter_num)
        packing = self.packing(epoch)
        b0 = s * self.batches_per_step
        b1 = min(b0 + self.batches_per_step, packing.num_batches)
        batches = [packing.batch(b) for b in range(b0, b1)]
        global_signals = sum(num_signals(self.ds, rows) for rows in batches)
        epoch_frac = epoch + b1 / packing.num_batches
        return batches[rank::world_size], global_signals, epoch_frac


def fixed_eval_batches(ds, batch_size, eval_iters, seed):
    """The first eval_iters causal batches of a fixed shuffle (same for every eval)."""
    rng = np.random.default_rng([seed, 1])
    packing = Packing(ds, rng.permutation(ds.kept), batch_size)
    return [packing.batch(b) for b in range(min(eval_iters, packing.num_batches))]
