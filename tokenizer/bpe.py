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
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:          # check the three conditions here
            new_ids.append(new_id)          # append new_id
            i += 2
        else:
            new_ids.append(ids[i])          # append ids[i]
            i += 1
    return new_ids


def train(text, vocab_size, verbose = False):
    """Learn BPE merges from text until the vocabulary reaches vocab_size."""
    ids = list(text.encode("utf-8"))  # 1. turn text into a list of byte values (0-255)
    num_merges = vocab_size - 256
    merges = {}                  # will store: (pair) -> new_id

    for k in range(num_merges):
        counts = get_pair_counts(ids)
        pair = max(counts, key=counts.get)  # 2. the pair with the highest count
        new_id = 256 + k
        ids = merge(ids, pair, new_id)             # 3. merge that pair everywhere in ids
        merges[pair] = new_id
        if verbose:
            print(f"merge {k+1}: {pair} -> {new_id} ({counts[pair]} times)")

    return merges


def build_vocab(merges):
    """Map every token id to the bytes it stands for.
    Example: if merges has (104, 101) -> 256, then vocab[256] == b'he'
    """
    vocab = {idx: bytes([idx]) for idx in range(256)}   # all 256 single bytes

    for (a, b), new_id in merges.items():
        vocab[new_id] = vocab[a] + vocab[b]                       # children always exist: merges is in training order

    return vocab


def decode(ids, vocab):
    """Turn a list of token ids back into a string.
    Example: decode([104, 105], vocab) -> 'hi'
    """
    text_bytes = b"".join(vocab[idx] for idx in ids)       # hint: bytes for each id
    return text_bytes.decode("utf-8", errors="replace")   # hint: what shows � instead of crashing?



if __name__ == "__main__":
    with open("data/tinystories_valid.txt", encoding="utf-8") as f:
        text = f.read()[:100_000]        # first 100k characters only, for speed

    merges = train(text, vocab_size=276, verbose=True)  # 20 merges, just to test

    vocab = build_vocab(merges)
    for new_id in merges.values():
        print(new_id, vocab[new_id])