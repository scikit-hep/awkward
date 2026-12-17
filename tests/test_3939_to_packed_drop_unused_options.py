# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


def test_issue_reproducer():
    array = ak.Array(
        [
            [
                {"pt": 100.0, "eta": 0.5},
                {"pt": 200.0, "eta": 1.0},
                {"pt": 300.0, "eta": 1.5},
            ],
            [
                {"pt": 150.0, "eta": -0.5},
                {"pt": 250.0, "eta": -1.0},
                None,
            ],
        ]
    )[:1]

    # default behaviour is unchanged: to_packed preserves the type
    assert ak.to_packed(array).type == array.type

    packed = ak.to_packed(array, drop_unused_options=True)
    assert str(packed.type) == "1 * var * {pt: float64, eta: float64}"
    assert packed.to_list() == array.to_list()
    assert packed.type == ak.drop_none(array).type


def test_keeps_options_with_missing_values():
    array = ak.Array([[1, None], [2, 3]])
    packed = ak.to_packed(array, drop_unused_options=True)
    assert packed.type == array.type
    assert packed.to_list() == [[1, None], [2, 3]]

    packed = ak.to_packed(array[1:], drop_unused_options=True)
    assert str(packed.type) == "1 * var * int64"
    assert packed.to_list() == [[2, 3]]


def test_nested_options():
    array = ak.Array([[[1, 2], None], [[None, 3]]])

    packed = ak.to_packed(array[:1], drop_unused_options=True)
    assert str(packed.type) == "1 * var * option[var * int64]"
    assert packed.to_list() == [[[1, 2], None]]

    packed = ak.to_packed(array[1:], drop_unused_options=True)
    assert str(packed.type) == "1 * var * var * ?int64"
    assert packed.to_list() == [[[None, 3]]]


@pytest.mark.parametrize(
    "layout",
    [
        ak.contents.UnmaskedArray(ak.contents.NumpyArray(np.arange(3))),
        ak.contents.ByteMaskedArray(
            ak.index.Index8(np.array([1, 1, 1], dtype=np.int8)),
            ak.contents.NumpyArray(np.arange(3)),
            valid_when=True,
        ),
        ak.contents.BitMaskedArray(
            ak.index.IndexU8(np.array([0b111], dtype=np.uint8)),
            ak.contents.NumpyArray(np.arange(3)),
            valid_when=True,
            length=3,
            lsb_order=True,
        ),
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([2, 0, 1])),
            ak.contents.NumpyArray(np.arange(3)),
        ),
    ],
)
def test_option_layouts(layout):
    packed = ak.to_packed(layout, drop_unused_options=True, highlevel=False)
    assert not packed.is_option
    assert packed.to_list() == layout.to_list()

    # default behaviour is unchanged
    assert ak.to_packed(layout, highlevel=False).is_option


def test_empty_option():
    array = ak.Array([None, 1])[:0]
    packed = ak.to_packed(array, drop_unused_options=True)
    assert str(packed.type) == "0 * int64"


def test_record():
    record = ak.Array([{"x": 1, "y": None}, {"x": None, "y": 2}])[0]
    packed = ak.to_packed(record, drop_unused_options=True)
    assert isinstance(packed, ak.Record)
    assert str(packed.type) == "{x: int64, y: ?int64}"
    assert packed.to_list() == {"x": 1, "y": None}


def test_typetracer_raises():
    array = ak.Array([[1, None], [2, 3]], backend="typetracer")
    assert ak.to_packed(array).type == array.type
    with pytest.raises(TypeError, match="depends on the values"):
        ak.to_packed(array, drop_unused_options=True)


def _assert_packed(layout):
    def check(node, **kwargs):
        assert not isinstance(node, (ak.contents.ListArray, ak.contents.IndexedArray))
        if isinstance(node, ak.contents.ListOffsetArray):
            assert node.offsets[0] == 0

    ak._do.recursively_apply(layout, check, return_array=False)


@pytest.mark.parametrize(
    "array",
    [
        ak.Array([[1, 2], [3], None])[:2],
        ak.Array([{"x": [1, 2, 3]}, {"x": [4]}, None])[:2],
        ak.Array([[[1, 2], [3]], [None]])[:1],
        ak.Array(["a", "b", None])[:2],
        ak.Array([[1, 2, 3]] * 10 + [None])[3:10],
    ],
)
def test_output_is_packed(array):
    packed = ak.to_packed(array, drop_unused_options=True, highlevel=False)
    _assert_packed(packed)
    assert not ak.Array(packed).layout.is_option
    assert packed.to_list() == array.to_list()


def test_categorical_parameters_kept():
    categorical = ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array([0, 1, 0])),
        ak.to_layout(["a", "b"]),
        parameters={"__array__": "categorical"},
    )
    assert str(ak.Array(categorical).type) == "3 * ?categorical[type=string]"

    packed = ak.to_packed(categorical, drop_unused_options=True)
    assert str(packed.type) == "3 * categorical[type=string]"
    assert packed.to_list() == ["a", "b", "a"]
