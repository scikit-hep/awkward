# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak

pyarrow = pytest.importorskip("pyarrow")


def test():
    for array in (ak.Array([1.1, 2.2]), ak.Array([[1.1], [2.2]])):
        arrow = ak.to_arrow(array)
        empty = arrow.slice(0, 0)
        for chunks in ([], [empty], [empty, empty]):
            result = ak.from_arrow(pyarrow.chunked_array(chunks, type=arrow.type))
            assert result.to_list() == []
            assert result.type.content == array.type.content


def test_null_type():
    result = ak.from_arrow(pyarrow.chunked_array([], type=pyarrow.null()))
    assert str(result.type) == "0 * ?unknown"
