# Saves BabyLM (strict-small) in the document-based format (see data/common.py).
# Every row of the dataset (a single utterance/line) is one document.
# Run from the repo root: uv run python -m data.babylm10m.prepare

import os

from datasets import load_dataset  # huggingface datasets
from transformers import AutoTokenizer

from data.common import write_doc_split, write_meta

# number of workers in .map() call
# good number to use is ~order number of cpu cores // 2
num_proc = 8

tokenizer = AutoTokenizer.from_pretrained('tokenizers/babylm10m')

if __name__ == '__main__':
    raw_dataset = load_dataset(
        'BabyLM-community/BabyLM-2026-Strict-Small', split='train'
    )

    dataset = raw_dataset.train_test_split(0.2, seed=42)

    dataset['val'] = dataset.pop('test')  # rename the test split to val

    def tokenize(examples):
        ids = tokenizer.encode(examples['text'], add_special_tokens=False)
        return {'ids': ids, 'len': len(ids)}

    tokenized = dataset.map(
        tokenize,
        remove_columns=['text'],
        desc='tokenizing the splits',
        num_proc=num_proc,
    )

    out_dir = os.path.dirname(__file__)
    for split, dset in tokenized.items():
        write_doc_split(dset, out_dir, split)
    write_meta(out_dir, tokenizer)
