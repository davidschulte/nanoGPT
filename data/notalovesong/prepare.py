# Toy dataset in the document-based format (see data/common.py): every document is
# the single sentence 'This is not a love song.'; train and val are identical.
# Run from the repo root: uv run python -m data.notalovesong.prepare

import os

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

from data.common import write_doc_split, write_meta

tokenizer = AutoTokenizer.from_pretrained('tokenizers/notalovesong')

num_docs = 100
raw_dataset = ['This is not a love song.' for _ in range(num_docs)]

if __name__ == '__main__':

    def tokenize(examples):
        ids = tokenizer.encode(examples['text'], add_special_tokens=False)
        return {'ids': ids, 'len': len(ids)}

    split = Dataset.from_dict({'text': raw_dataset})
    dataset = DatasetDict({'train': split, 'val': split})
    tokenized = dataset.map(
        tokenize,
        remove_columns=['text'],
        desc='tokenizing the splits',
    )

    out_dir = os.path.dirname(__file__)
    for split, dset in tokenized.items():
        write_doc_split(dset, out_dir, split, total_batches=1)
    write_meta(out_dir, tokenizer)
