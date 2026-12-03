import json

from tokenizer.bpe import (
    GPT2_PATTERN, SPECIAL_TOKEN, build_vocab, decode, encode, get_special_id, train,
)


class Tokenizer:
    """Byte-level BPE tokenizer: holds learned merges and the vocab built from them."""

    def __init__(self, merges=None):
        self.merges = merges if merges is not None else {}
        self.vocab = build_vocab(self.merges)

    def train(self, text, vocab_size, verbose=False):
        self.merges = train(text, vocab_size, verbose=verbose)
        self.vocab = build_vocab(self.merges)

    def encode(self, text):
        return encode(text, self.merges)

    def decode(self, ids):
        return decode(ids, self.vocab)

    def save(self, path):
        """Write the tokenizer to a JSON file."""
        data = {
            "pattern": GPT2_PATTERN,
            "special_token": SPECIAL_TOKEN,
            "merges": [list(pair) for pair in self.merges],   # in training order
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        """Create a Tokenizer from a file written by save()."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        merges = {tuple(pair): 256 + i for i, pair in enumerate(data["merges"])}
        return cls(merges)

    @property
    def special_id(self):
        return get_special_id(self.merges)

    @property
    def vocab_size(self):
        return len(self.vocab)