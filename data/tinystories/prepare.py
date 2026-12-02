# Saves TinyStories in the document-based format (see data/common.py).
# Every story is one document.
# Run from the repo root: uv run python -m data.tinystories.prepare

import os

from datasets import load_dataset  # huggingface datasets
from transformers import AutoTokenizer

from data.common import write_doc_split, write_meta

# number of workers in .map() call
# good number to use is ~order number of cpu cores // 2
num_proc = 8

# number of workers in load_dataset() call
# best number might be different from num_proc above as it also depends on NW speed.
# it is better than 1 usually though
num_proc_load_dataset = num_proc

tokenizer = AutoTokenizer.from_pretrained('tokenizers/tinystories')

if __name__ == '__main__':
    dataset = load_dataset('roneneldan/TinyStories', num_proc=num_proc_load_dataset)

    dataset['val'] = dataset.pop('validation')  # rename the test split to val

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
