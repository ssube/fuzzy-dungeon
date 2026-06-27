import numpy as np

from dungeon.rl.encode import encode_prose, tokenize


def test_tokenize_lowercases_and_splits() -> None:
    assert tokenize("Monster EAST, dist 3!") == ["monster", "east", "dist", "3"]


def test_encoding_is_deterministic_and_normalized() -> None:
    a = encode_prose("monster east near", dim=64)
    b = encode_prose("monster east near", dim=64)
    assert np.array_equal(a, b)
    assert a.shape == (64,)
    assert abs(float(np.linalg.norm(a)) - 1.0) < 1e-5


def test_empty_text_is_zero_vector() -> None:
    v = encode_prose("", dim=32)
    assert float(np.linalg.norm(v)) == 0.0


def test_distinct_prose_differs() -> None:
    east = encode_prose("monster east near", dim=128)
    west = encode_prose("monster west near", dim=128)
    assert not np.array_equal(east, west)
