# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

reducers = [
    ak.sum,
    ak.prod,
    ak.min,
    ak.max,
    ak.argmin,
    ak.argmax,
    ak.count,
    ak.count_nonzero,
    ak.any,
    ak.all,
    ak.mean,
    ak.var,
    ak.std,
    ak.ptp,
    ak.nansum,
    ak.nanprod,
    ak.nanmin,
    ak.nanmax,
    ak.nanargmin,
    ak.nanargmax,
    ak.nanmean,
    ak.nanvar,
    ak.nanstd,
]

strings = [
    ak.Array(["abc", "d", ""]),
    ak.Array([b"abc", b"d"]),
    ak.Array(["abc", None, "d"]),
    ak.Array([["abc", "d"], [], ["e"]]),
    ak.to_regular(ak.Array(["ab", "cd"]), axis=1),
]


@pytest.mark.parametrize("backend", ["cpu", "typetracer"])
@pytest.mark.parametrize("axis", [None, 0, -1])
@pytest.mark.parametrize("array", strings)
@pytest.mark.parametrize("reducer", reducers)
def test_reducers(reducer, array, axis, backend):
    array = ak.to_backend(array, backend)
    with pytest.raises(TypeError, match="cannot reduce strings or bytestrings"):
        reducer(array, axis=axis)


@pytest.mark.parametrize(
    "function",
    [
        lambda x: ak.moment(x, 2, axis=-1),
        lambda x: ak.covar(x, x, axis=-1),
        lambda x: ak.corr(x, x, axis=-1),
        lambda x: ak.linear_fit(x, x, axis=-1),
    ],
    ids=["moment", "covar", "corr", "linear_fit"],
)
def test_statistics(function):
    with pytest.raises(TypeError, match="cannot reduce strings or bytestrings"):
        function(ak.Array(["abc", "d"]))


@pytest.mark.parametrize(
    "function",
    [
        np.sum,
        np.prod,
        np.min,
        np.max,
        np.argmin,
        np.argmax,
        np.mean,
        np.ptp,
        np.any,
        np.all,
        np.count_nonzero,
        np.var,
        np.std,
    ],
)
def test_numpy_reducers(function):
    with pytest.raises(TypeError, match="cannot reduce strings or bytestrings"):
        function(ak.Array(["abc", "d"]))


def test_record_reducer_overloads_still_apply():
    def total(array, mask):
        return ak.contents.RecordArray(
            [ak.sum(array["x"], axis=-1, mask_identity=False, highlevel=False)],
            ["x"],
        )

    behavior = {(ak.sum, "Named"): total}
    array = ak.Array(
        [[{"x": 1, "name": "a"}, {"x": 2, "name": "bc"}], []],
        with_name="Named",
        behavior=behavior,
    )
    assert ak.sum(array, axis=1).to_list() == [{"x": 3}, {"x": 0}]


def test_records_without_overloads():
    with pytest.raises(TypeError, match=r"no ak\.sum overloads for custom types"):
        ak.sum(ak.Array([[{"x": 1, "name": "a"}]]), axis=1)


def test_string_operations_still_work():
    array = ak.Array(["d", "abc", "", "abc"])
    assert ak.sort(array).to_list() == ["", "abc", "abc", "d"]
    assert ak.argsort(array).to_list() == [2, 1, 3, 0]
    assert np.unique(array).to_list() == ["", "abc", "d"]
    assert (array == "abc").to_list() == [False, True, False, True]
    assert ak.num(array, axis=0) == 4


def test_numbers_still_reduce():
    array = ak.Array([[1.0, 2.0, 3.0], [], [4.0]])
    assert ak.sum(array, axis=-1).to_list() == [6.0, 0.0, 4.0]
    assert ak.max(array, axis=None) == 4.0
