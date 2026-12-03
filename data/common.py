"""Shared helpers for the document-based dataset format.

Each split is stored as
- {split}.bin: all documents' raw token ids (no BOS/EOS) concatenated, uint16
- {split}_offsets.npy: int64 document boundaries, length num_docs + 1, so document i
  is tokens[offsets[i]:offsets[i + 1]]
and meta.pkl holds vocab_size, bos_id and eos_id. BOS/EOS are added at load time.

Optional meta keys (see dataloader.DocDataset):
- target: 'all' (default; language modelling on [BOS] doc [EOS]) or 'last' (only the
  last token of each document is predicted, from the tokens before it; no BOS/EOS)
- pad_id: token id used at padding positions (default: eos_id)
- eval_splits: splits evaluated during training (default: ['val'])
"""

import os
import pickle

import numpy as np
from tqdm import tqdm


def write_meta(out_dir, tokenizer, extra=None):
    meta = {
        'vocab_size': len(tokenizer),
        'bos_id': tokenizer.bos_token_id,
        'eos_id': tokenizer.eos_token_id,
        **(extra or {}),
    }
    if meta.get('target', 'all') == 'all':
        assert meta['bos_id'] is not None and meta['eos_id'] is not None
    else:
        assert meta.get('pad_id') is not None
    with open(os.path.join(out_dir, 'meta.pkl'), 'wb') as f:
        pickle.dump(meta, f)
    print(f'wrote meta {meta}')


def write_doc_split(dset, out_dir, split, total_batches=1024):
    """Write a tokenized HF dataset with columns 'ids' and 'len' to disk."""
    lens = np.asarray(dset['len'], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    arr_len = int(offsets[-1])

    filename = os.path.join(out_dir, f'{split}.bin')
    # uint16 is enough since all our vocabularies are < 2**16
    arr = np.memmap(filename, dtype=np.uint16, mode='w+', shape=(arr_len,))
    total_batches = min(total_batches, len(dset))
    idx = 0
    for batch_idx in tqdm(range(total_batches), desc=f'writing {filename}'):
        # Batch together samples for faster write
        batch = dset.shard(
            num_shards=total_batches, index=batch_idx, contiguous=True
        ).with_format('numpy')
        arr_batch = np.concatenate(batch['ids'])
        arr[idx : idx + len(arr_batch)] = arr_batch
        idx += len(arr_batch)
    arr.flush()
    assert idx == arr_len

    np.save(os.path.join(out_dir, f'{split}_offsets.npy'), offsets)
    print(f'{split}: {len(lens):,} docs, {arr_len:,} tokens')
