from tokenizer.bpe import get_pair_counts, merge, train, build_vocab, decode


def test_get_pair_counts():
    assert get_pair_counts([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_merge_pair_at_end():
    assert merge([5, 1, 2], (1, 2), 99) == [5, 99]
    
    
def test_train():
    text = "aaabdaaabac"
    merges = train(text, vocab_size=259)   # 256 + 3 merges

    # 1. Exactly the number of merges we asked for
    assert len(merges) == 3

    # 2. New IDs start at 256 and go up by 1
    assert sorted(merges.values()) == [256, 257, 258]

    # 3. First merge = most frequent pair. 'a' = 97, 'b' = 98
    assert merges[(97, 97)] == 256
    

def test_build_vocab():
    merges = train("aaabdaaabac", vocab_size=259)
    vocab = build_vocab(merges)

    # 1. 256 single bytes + the merged tokens
    assert len(vocab) == 259

    # 2. a base byte maps to itself
    assert vocab[97] == b'a'            # hint: bytes literal for 'a'

    # 3. each merged token is its children joined
    assert vocab[256] == b'aa'
    assert vocab[257] == b'aaa'
    assert vocab[258] == b'aaab'
    
    
def test_decode():
    merges = train("aaabdaaabac", vocab_size=259)
    vocab = build_vocab(merges)

    # 1. plain bytes decode to themselves
    assert decode([104, 105], vocab) == 'hi'

    # 2. merged tokens expand to their full text
    #    258 = 'aaab', 100 = 'd'
    assert decode([258, 100], vocab) == 'aaabd'

    # 3. a lone half-character becomes the replacement character
    assert decode([195], vocab) == "\ufffd"