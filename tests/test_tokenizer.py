from tokenizer.tokenizer import Tokenizer


def test_tokenizer_train_encode_decode():
    tok = Tokenizer()
    tok.train("aaabdaaabac", vocab_size=259)

    assert tok.encode("aaab") == [258]
    assert tok.special_id == 259                        # same as get_special_id gave before
    assert tok.vocab_size == 260                          # 256 bytes + 3 merges + 1 special

    text = "hi<|endoftext|>aaab"
    assert tok.decode(tok.encode(text)) == text
    
    
def test_save_load_roundtrip(tmp_path):
    tok = Tokenizer()
    tok.train("aaabdaaabac", vocab_size=259)

    path = tmp_path / "tokenizer.json"
    tok.save(path)
    loaded = Tokenizer.load(path)

    assert loaded.merges == tok.merges                 # same rules, same ids, same order
    text = "aaab<|endoftext|>hi"
    assert loaded.encode(text) == tok.encode(text)     # behaves identically