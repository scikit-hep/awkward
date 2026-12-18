# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from tests.test_4478_cuda_callbacks import load_callbacks


@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize(
    "words",
    [
        [],
        [b""] * 9,
        [b"a", b"a\x00", b"a\x00\x00", b"", b"\x00", b"\xff", b"\x80"],
        [b"abcdefgh", b"abcdefgh\x00", b"abcdefghb", b"abcdefgha", b"abcdefgh"],
        [b"z" * 10000, b"", b"a", b"", b"b" * 300, b""],
        [bytes([x]) for x in range(255, -1, -1)],
    ],
)
def test_prefix_and_byte_gather(monkeypatch, ascending, words):
    module = load_callbacks(monkeypatch)
    prefix = b"unused"
    data = np.frombuffer(prefix + b"".join(words) + b"tail", dtype=np.uint8)
    offsets = np.array(
        [len(prefix), *(len(prefix) + np.cumsum([len(w) for w in words]))],
        dtype=np.int64,
    )
    order = module._string_order(
        data,
        offsets[:-1],
        offsets[1:],
        np.zeros(len(words), dtype=np.int64),
        len(words),
        ascending,
    )
    assert order.tolist() == sorted(
        range(len(words)), key=lambda i: words[i], reverse=not ascending
    )
    output = np.full(len(data) + 3, 123, dtype=np.uint8)
    output_offsets = np.full(len(offsets) + 2, -99, dtype=np.int64)
    module.awkward_NumpyArray_sort_asstrings_uint8(
        output, data, offsets, len(offsets), output_offsets, ascending, True
    )
    expected = sorted(words, reverse=not ascending)
    packed = b"".join(expected)
    assert output[: len(packed)].tobytes() == packed
    assert np.all(output[len(packed) :] == 123)
    assert output_offsets[: len(offsets)].tolist() == [
        0,
        *np.cumsum([len(w) for w in expected]),
    ]
    assert output_offsets[len(offsets) :].tolist() == [-99, -99]
