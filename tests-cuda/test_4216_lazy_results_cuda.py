# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak
from awkward._connect import cuda

pytest.importorskip("cupy")


@pytest.mark.parametrize("reduce", [False, True])
def test_fused_metadata_matches_eager(reduce):
    array = ak.Array(
        [[1, 2], [], [3]],
        backend="cuda",
        attrs={"unit": "GeV"},
        named_axis={"event": -2, "track": -1},
    )
    expr = cuda.lazy(array) * 2 + 1
    expected = array * 2 + 1
    if reduce:
        expr = expr.sum()
        expected = ak.sum(expected, axis=-1)

    actual = expr.compute()
    assert expr.executor.fused_hits["cuda"] == 1
    assert ak.to_list(actual) == ak.to_list(expected)
    assert actual.named_axis == expected.named_axis
    assert actual.attrs == expected.attrs
    assert array.named_axis == {"event": -2, "track": -1}
