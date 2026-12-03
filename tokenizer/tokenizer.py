from tokenizer.bpe import build_vocab, decode, encode, get_special_id, train


class Tokenizer:
    """Byte-level BPE tokenizer: holds learned merges and the vocab built from them."""

    def __init__(self, merges=None):
        self.merges = merges if merges is not None else {}
        self.vocab = build_vocab(self.merges)

    def train(self, text, vocab_size, verbose=False):
        self.merges = train(text, vocab_size, verbose=verbose)                    # hint: the train function from bpe.py
        self.vocab = build_vocab(self.merges)                      # hint: rebuild from the new merges

    def encode(self, text):
        return encode(text, self.merges)                           # hint: bpe's encode, with this tokenizer's merges

    def decode(self, ids):
        return decode(ids, self.vocab)                          # hint: bpe's decode, with this tokenizer's vocab

    @property
    def special_id(self):
        return get_special_id(self.merges)

    @property
    def vocab_size(self):
        return len(self.vocab)