SPECIAL_TOKEN = "<|endoftext|>"


def get_pair_counts(ids):
    """Count how often each adjacent pair appears.
    Example: [1, 2, 3, 1, 2] -> {(1, 2): 2, (2, 3): 1, (3, 1): 1}
    """
    counts = {}
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`.
    Example: merge([1, 2, 3, 1, 2], (1, 2), 99) -> [99, 3, 99]
    """
    new_ids = []
    i = 0
    while i < len(ids):
        # a next element exists, and the two elements match the pair
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            new_ids.append(new_id)
            i += 2      # skip both elements of the pair
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


def train(text, vocab_size, verbose=False):
    """Learn BPE merges from text until the vocabulary reaches vocab_size.
    Returns merges: {(a, b): new_id}, in the order they were learned.
    """
    if vocab_size < 256:
        raise ValueError(f"vocab_size must be at least 256, got {vocab_size}")
    
    text = text.replace(SPECIAL_TOKEN, "")
    ids = list(text.encode("utf-8"))    # text -> byte values 0-255
    num_merges = vocab_size - 256       # 256 base bytes + learned merges
    merges = {}

    for k in range(num_merges):
        counts = get_pair_counts(ids)
        if not counts:                  # only 0 or 1 tokens left: nothing to merge
            break
        pair = max(counts, key=counts.get)      # most frequent pair
        new_id = 256 + k
        ids = merge(ids, pair, new_id)          # next round counts the merged ids
        merges[pair] = new_id
        if verbose:
            print(f"merge {k + 1}: {pair} -> {new_id} ({counts[pair]} times)")

    return merges


def get_special_id(merges):
    """The id for SPECIAL_TOKEN: right after the last learned merge."""
    return 256 + len(merges)  


def build_vocab(merges):
    """Map every token id to the bytes it stands for.
    Example: if merges has (104, 101) -> 256, then vocab[256] == b'he'
    """
    vocab = {idx: bytes([idx]) for idx in range(256)}   # all 256 single bytes

    # merges is in training order, so both children always exist already
    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]
        
    vocab[get_special_id(merges)] = SPECIAL_TOKEN.encode("utf-8")
    return vocab


def decode(ids, vocab):
    """Turn a list of token ids back into a string.
    Example: decode([104, 105], vocab) -> 'hi'
    """
    # join bytes first: one character may be split across two tokens
    text_bytes = b"".join(vocab[idx] for idx in ids)
    # invalid UTF-8 (e.g. half a character) becomes � instead of crashing
    return text_bytes.decode("utf-8", errors="replace")


def _encode_chunk(text, merges):
    """Encode plain text (no special tokens) into ids using learned merges."""
    
    ids = list(text.encode("utf-8"))

    while len(ids) >= 2:
        counts = get_pair_counts(ids)
        # pair whose rule was learned earliest; pairs with no rule count as infinity
        pair = min(counts, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break       # no rule applies to any pair: done
        ids = merge(ids, pair, merges[pair])

    return ids


def encode(text, merges):
    """Turn a string into token ids; SPECIAL_TOKEN becomes a single id.
    Example: encode(" the ", merges) -> [271]
    """
    parts = text.split(SPECIAL_TOKEN)
    ids = []
    for i, part in enumerate(parts):
        if i > 0:                                  # a marker came before this part
            ids.append(get_special_id(merges))                        
        ids.extend(_encode_chunk(part, merges))                            
    return ids
               


if __name__ == "__main__":
    with open("data/tinystories_valid.txt", encoding="utf-8") as f:
        text = f.read()[:100_000]       # first 100k characters only, for speed

    merges = train(text, vocab_size=276, verbose=True)     # 20 merges, just to test

    vocab = build_vocab(merges)
    for new_id in merges.values():
        print(new_id, vocab[new_id])

    print(encode(" the ", merges))
    print(encode("the", merges))
    text_check = "Once upon a time, there was a little girl."
    print(decode(encode(text_check, merges), vocab) == text_check)
    
    story = "Once upon a time.<|endoftext|>The end."
    ids = encode(story, merges)
    print(ids)
    print(decode(ids, vocab) == story)