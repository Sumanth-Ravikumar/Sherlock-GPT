from tokenizer.bpe import get_pair_counts, merge


def test_get_pair_counts():
    assert get_pair_counts([1, 2, 3, 1, 2]) == {(1, 2): 2, (2, 3): 1, (3, 1): 1}


def test_merge():
    assert merge([1, 2, 3, 1, 2], (1, 2), 99) == [99, 3, 99]


def test_merge_pair_at_end():
    assert merge([5, 1, 2], (1, 2), 99) == [5, 99]