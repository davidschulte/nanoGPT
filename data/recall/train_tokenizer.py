# Fixed (untrained) tokenizer for the synthetic recall task: one token per symbol.
# The symbols in the txt files are separated by single spaces, which carry no
# information, so the whitespace is only used to split. No special tokens (no BOS/EOS):
# the task is to predict the last token (the answer), not to model the text.
# Run from the repo root: uv run python data/recall/train_tokenizer.py

import string

from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from tokenizers import Tokenizer

SYMBOLS = list(string.digits) + list(string.ascii_lowercase) + ['?', '=']

if __name__ == '__main__':
    vocab = {s: i for i, s in enumerate(SYMBOLS)}
    tok = Tokenizer(WordLevel(vocab))  # no unk token: unknown symbols raise
    tok.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok)
    tokenizer.save_pretrained('tokenizers/recall')
    print(f'vocab ({len(tokenizer)}): {tokenizer.get_vocab()}')
