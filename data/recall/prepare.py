# Synthetic associative recall in the document-based format (see data/common.py).
#
# Each line is one document: key/value pairs (key a-z, unique within the line; value
# 0-9), then '?', a query key, '=' and the value that followed the query key, e.g.
#   y 4 n 2 b 1 ? n = 2
# Only the answer (the last token) is trained on: meta target='last', so there is no
# BOS/EOS, the inputs are everything up to '=' and the single target is the answer.
#
# Splits: train (train.txt), val (valid.txt, a separate split; only some 1-2 pair lines
# also occur in train, since there are few such lines) and the test files
# test_len{4,8,16,24} (the number is the number of pairs; train has 1-16 pairs, so
# test_len24 is longer than anything seen in training).
#
# Run from the repo root, after data/recall/train_tokenizer.py:
#   uv run python -m data.recall.prepare

import os

from datasets import Dataset
from transformers import AutoTokenizer

from data.common import write_doc_split, write_meta

data_dir = os.path.dirname(__file__)
# split name -> txt file (without .txt)
files = {
    'train': 'train',
    'val': 'valid',
    'test_len4': 'test_len4',
    'test_len8': 'test_len8',
    'test_len16': 'test_len16',
    'test_len24': 'test_len24',
}


def read_lines(name):
    """Lines of data/recall/<name>.txt, checked to be well-formed recall examples."""
    with open(os.path.join(data_dir, f'{name}.txt')) as f:
        lines = [line.strip() for line in f if line.strip()]
    for line in lines:
        t = line.split()
        assert all(len(s) == 1 for s in t), line
        assert len(t) >= 6 and t[-4] == '?' and t[-2] == '=', line
        seq, query, answer = t[:-4], t[-3], t[-1]
        keys, values = seq[0::2], seq[1::2]
        assert len(keys) == len(values) and len(set(keys)) == len(keys), line
        assert all(k.isalpha() for k in keys) and all(v.isdigit() for v in values), line
        assert values[keys.index(query)] == answer, line
    return lines


if __name__ == '__main__':
    tokenizer = AutoTokenizer.from_pretrained('tokenizers/recall')

    splits = {name: read_lines(f) for name, f in files.items()}

    train_set = set(splits['train'])
    for name, lines in splits.items():
        if name != 'train':
            n = sum(line in train_set for line in lines)
            print(f'{name}: {len(lines):,} lines, {n:,} also in train')

    def tokenize(batch):
        ids = tokenizer(batch['text'], add_special_tokens=False)['input_ids']
        return {'ids': ids, 'len': [len(x) for x in ids]}

    for name, lines in splits.items():
        dset = Dataset.from_dict({'text': lines}).map(
            tokenize, batched=True, remove_columns=['text'], desc=f'tokenizing {name}'
        )
        write_doc_split(dset, data_dir, name, total_batches=min(256, len(lines)))
    write_meta(
        data_dir,
        tokenizer,
        extra={
            'target': 'last',
            'pad_id': 0,
            'eval_splits': [s for s in files if s != 'train'],
        },
    )
