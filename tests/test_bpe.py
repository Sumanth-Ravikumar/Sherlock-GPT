import pytest

from tokenizer.bpe import (
    build_vocab, count_pairs, decode, encode, get_pair_counts,
    get_special_id, merge, train,
)


def test_get_pair_counts():
    assert get_pair_counts([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_merge_pair_at_end():
    assert merge([5, 1, 2], (1, 2), 99) == [5, 99]


def test_train():
    merges = train("aaabdaaabac", vocab_size=259)   # 256 + 3 merges

    assert len(merges) == 3
    assert sorted(merges.values()) == [256, 257, 258]
    # 'aa' appears 4 times, the most frequent pair, so it is merged first
    assert merges[(97, 97)] == 256


def test_build_vocab():
    merges = train("aaabdaaabac", vocab_size=259)
    vocab = build_vocab(merges)

    assert len(vocab) == 260            # 256 bytes + 3 merges + 1 special
    assert vocab[97] == b'a'            # base byte maps to itself
    assert vocab[256] == b'aa'          # 97 + 97
    assert vocab[257] == b'aaa'         # 256 + 97
    assert vocab[258] == b'aaab'        # 257 + 98


def test_decode():
    merges = train("aaabdaaabac", vocab_size=259)
    vocab = build_vocab(merges)

    assert decode([104, 105], vocab) == "hi"        # plain bytes
    assert decode([258, 100], vocab) == "aaabd"     # merged token expands
    assert decode([195], vocab) == "\ufffd"         # half a character -> �


def test_encode():
    merges = train("aaabdaaabac", vocab_size=259)

    # rules apply in order: aa -> 256, 256+a -> 257, 257+b -> 258
    assert encode("aaab", merges) == [258]
    # no matching rules: stays as raw bytes
    assert encode("hi", merges) == [104, 105]
    # edge cases: no pairs to merge
    assert encode("", merges) == []
    assert encode("a", merges) == [97]


def test_encode_decode_roundtrip():
    merges = train("aaabdaaabac", vocab_size=259)
    vocab = build_vocab(merges)

    for text in ["aaabdaaabac", "hello world", "", "héllo न 😀"]:
        assert decode(encode(text, merges), vocab) == text


def test_train_ignores_special_token():
    # the marker repeated 5 times, plus one real pair 'ab'
    text = "<|endoftext|>" * 5 + "ab"
    merges = train(text, vocab_size=257)    # learn just 1 merge

    # the only merge should be 'ab', not some piece of the marker like '<|'
    assert merges == {(97, 98): 256}


def test_special_token_in_vocab():
    merges = train("aaabdaaabac", vocab_size=259)    # 3 merges: ids 256-258
    vocab = build_vocab(merges)

    assert get_special_id(merges) == 259              # the id right after the last merge
    assert vocab[get_special_id(merges)] == b"<|endoftext|>"


def test_encode_special_token():
    merges = train("aaabdaaabac", vocab_size=259)
    vocab = build_vocab(merges)
    sid = get_special_id(merges)    # 259

    ids = encode("aaab<|endoftext|>aaab", merges)

    assert ids == [258, sid, 258]                           # marker is ONE id
    assert decode(ids, vocab) == "aaab<|endoftext|>aaab"    # and decodes back


def test_train_rejects_small_vocab():
    with pytest.raises(ValueError):
        train("hello", vocab_size=100)       # less than 256 bytes: impossible


def test_train_stops_when_no_pairs_left():
    merges = train("ab", vocab_size=300)     # asks for 44 merges, only 1 possible
    assert merges == {(97, 98): 256}         # the only pair in "ab"


def test_count_pairs():
    words = [([1, 2, 3], 2), ([1, 2], 5)]   # [1,2,3] appears 2x, [1,2] appears 5x
    assert count_pairs(words) == {(1, 2): 7, (2, 3): 2}

    # a pair that appears twice inside one word
    words = [([1, 2, 1, 2], 3)]
    assert count_pairs(words) == {(1, 2): 6, (2, 1): 3}


def test_train_merges_stay_inside_words():
    # pieces: 'a', ' b', ' a', ' b', ' a', ' b'
    merges = train("a b a b a b", vocab_size=257)    # learn 1 merge

    # ' b' (32, 98) appears 3x inside pieces; 'a ' (97, 32) crosses a word boundary
    assert merges == {(32, 98): 256}