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
        if i != len(ids) and ids[i] == pair[0] and ids[i+1] == pair[1]:          # check the three conditions here
            new_ids.append(new_id)          # append new_id
            i += 2
        else:
            new_ids.append(ids[i])          # append ids[i]
            i += 1
    return new_ids


if __name__ == "__main__":
    print(get_pair_counts([1, 2, 3, 1, 2]))
    print(merge([1, 2, 3, 1, 2], (1, 2), 99))
    