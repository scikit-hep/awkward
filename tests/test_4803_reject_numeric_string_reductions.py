# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import functools

import numpy as np
import pytest

import awkward as ak

NUMERIC_REDUCERS = [
    ak.sum,
    ak.prod,
    ak.min,
    ak.max,
    ak.argmin,
    ak.argmax,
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


def string_layouts(binary):
    values = [b"abc", b"d"] if binary else ["é", "d"]
    flat = ak.Array(values).layout
    uniform = ak.Array([b"ab", b"cd"] if binary else ["ab", "cd"]).layout
    return {
        "offsets": flat,
        "nonzero_offsets": ak.Array(values + values)[1:].layout,
        "empty_strings": ak.Array([b"", b""] if binary else ["", ""]).layout,
        "empty_array": flat[:0],
        "listarray": ak.contents.ListArray(
            flat.offsets[:-1],
            flat.offsets[1:],
            flat.content,
            parameters=flat.parameters,
        ),
        "regular_string": ak.contents.RegularArray(
            uniform.content, 2, parameters=uniform.parameters
        ),
        "ragged": ak.Array([values, [], values[:1]]).layout,
        "option": ak.Array([values[0], None, values[1]]).layout,
        "indexed": ak.contents.IndexedArray(
            ak.index.Index64(np.array([1, 0, 1])), flat
        ),
    }


@pytest.mark.parametrize("binary", [False, True], ids=["utf8", "bytes"])
@pytest.mark.parametrize("layout_name", list(string_layouts(False)))
@pytest.mark.parametrize("backend", ["cpu", "typetracer"])
@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize("reducer", NUMERIC_REDUCERS)
def test_reject_numeric_reductions(binary, layout_name, backend, axis, reducer):
    layout = string_layouts(binary)[layout_name]
    if backend == "typetracer":
        layout = layout.to_typetracer(forget_length=True)
    with pytest.raises(
        TypeError, match=r"cannot use reducer .* with string or bytestring values"
    ):
        reducer(ak.Array(layout), axis=axis)


@pytest.mark.parametrize("reducer", [getattr(np, f.__name__) for f in NUMERIC_REDUCERS])
@pytest.mark.parametrize("axis", [-1, 0, None])
def test_numpy_dispatch(reducer, axis):
    with pytest.raises(
        TypeError, match=r"cannot use reducer .* with string or bytestring values"
    ):
        reducer(ak.Array(["abc", "d"]), axis=axis)


@pytest.mark.parametrize("reducer", [ak.sum, ak.max, ak.mean, ak.var, ak.std])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("mask_identity", [False, True])
def test_keepdims_and_mask_identity(reducer, keepdims, mask_identity):
    with pytest.raises(TypeError, match="string or bytestring"):
        reducer(
            ak.Array([["abc", "d"], []]),
            axis=-1,
            keepdims=keepdims,
            mask_identity=mask_identity,
        )


@pytest.mark.parametrize("order", [0, 1, 2, 3])
@pytest.mark.parametrize("axis", [-1, None])
def test_moments(order, axis):
    with pytest.raises(TypeError, match="string"):
        ak.moment(ak.Array(["abc", "d"]), order, axis=axis)


@pytest.mark.parametrize("reducer", NUMERIC_REDUCERS)
@pytest.mark.parametrize("axis", [-1, 0, None])
@pytest.mark.parametrize("values", [["abc", "d"], ["é", "e"], [b"\xff", b"\x00"]])
def test_explicit_numeric_byte_reductions(reducer, axis, values):
    strings = ak.Array(values)
    numbers = ak.without_parameters(strings)
    byte_lists = [
        list(value if isinstance(value, bytes) else value.encode("utf-8"))
        for value in values
    ]
    expected = reducer(ak.Array(byte_lists), axis=axis)
    assert ak.to_list(reducer(numbers, axis=axis)) == ak.to_list(expected)
    assert np.shares_memory(strings.layout.content.data, numbers.layout.content.data)
    np.testing.assert_array_equal(
        strings.layout.offsets.data, numbers.layout.offsets.data
    )
    assert strings.layout.content.data.flags.c_contiguous
    assert strings.layout.parameter("__array__") == (
        "bytestring" if isinstance(values[0], bytes) else "string"
    )
    assert ak.to_list(strings) == values


@pytest.mark.parametrize("reducer", [ak.count, ak.count_nonzero, ak.any, ak.all])
@pytest.mark.parametrize("axis", [-1, 0, None])
def test_existing_count_and_truth_contracts(reducer, axis):
    strings = ak.Array(["abc", "d"])
    expected = reducer(ak.Array([[97, 98, 99], [100]]), axis=0)
    assert ak.to_list(reducer(strings, axis=axis)) == ak.to_list(expected)


@pytest.mark.parametrize("reducer", [ak.sum, ak.min, ak.max])
def test_record_overload_with_string_field(reducer):
    def reduce_records(array, mask):
        return reducer(array["value"], axis=-1, highlevel=False)

    array = ak.Array(
        [[{"label": "abc", "value": 1}, {"label": "d", "value": 2}]],
        with_name="LabelledValue",
        behavior={(reducer, "LabelledValue"): reduce_records},
    )
    expected = {ak.sum: 3, ak.min: 1, ak.max: 2}[reducer]
    assert ak.to_list(reducer(array, axis=-1)) == [expected]


def test_other_statistics_reject_strings():
    array = ak.Array(["abc", "d"])
    for operation in (
        functools.partial(ak.covar, array),
        functools.partial(ak.corr, array),
        functools.partial(ak.linear_fit, array),
        ak.softmax,
    ):
        with pytest.raises(TypeError, match="string"):
            operation(array)
