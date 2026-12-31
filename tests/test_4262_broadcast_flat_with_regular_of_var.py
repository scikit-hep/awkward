import numpy as np
import pytest

import awkward as ak

to_list = ak.operations.to_list


@pytest.fixture
def regular_of_var():
    # 2 * 2 * var * int64
    return ak.to_regular(ak.Array([[[1], [2, 2]], [[3], []]]), axis=1)


def test_broadcast_arrays(regular_of_var):
    flat = ak.Array([10, 20])
    left, right = ak.broadcast_arrays(regular_of_var, flat)
    assert to_list(left) == [[[1], [2, 2]], [[3], []]]
    assert to_list(right) == [[[10], [10, 10]], [[20], []]]
    assert str(right.type) == "2 * 2 * var * int64"

    # the same as with a var outer dimension
    expected = ak.broadcast_arrays(ak.Array([[[1], [2, 2]], [[3], []]]), flat)[1]
    assert to_list(right) == to_list(expected)

    # argument order does not matter
    right, left = ak.broadcast_arrays(flat, regular_of_var)
    assert to_list(right) == [[[10], [10, 10]], [[20], []]]


def test_ufunc(regular_of_var):
    flat = ak.Array([10, 20])
    expected = [[[11], [12, 12]], [[23], []]]
    assert to_list(regular_of_var + flat) == expected
    assert to_list(flat + regular_of_var) == expected
    assert to_list(np.add(regular_of_var, flat)) == expected


def test_zip_and_transform(regular_of_var):
    flat = ak.Array([10, 20])
    zipped = ak.zip({"x": regular_of_var, "y": flat})
    assert to_list(zipped.y) == [[[10], [10, 10]], [[20], []]]

    def action(inputs, **kwargs):
        if all(isinstance(x, ak.contents.NumpyArray) for x in inputs):
            return (ak.contents.NumpyArray(inputs[0].data * inputs[1].data),)

    assert to_list(ak.transform(action, regular_of_var, flat)) == [
        [[10], [20, 20]],
        [[60], []],
    ]


@pytest.mark.parametrize(
    ("array", "expected"),
    [
        # 2 * 3 * var * int64
        (
            ak.to_regular(ak.Array([[[1], [], [2]], [[3, 3], [4], []]]), axis=1),
            [[[10], [], [10]], [[20, 20], [20], []]],
        ),
        # 2 * 2 * var * var * int64
        (
            ak.to_regular(ak.Array([[[[1]], [[2], []]], [[], [[3, 3]]]]), axis=1),
            [[[[10]], [[10], []]], [[], [[20, 20]]]],
        ),
        # 2 * var * 3 * var * int64
        (
            ak.to_regular(
                ak.Array([[[[1], [], [2]]], [[[3], [4], []], [[], [], [5]]]]), axis=2
            ),
            [[[[10], [], [10]]], [[[20], [20], []], [[], [], [20]]]],
        ),
        # 2 * 1 * var * int64
        (
            ak.to_regular(ak.Array([[[1, 2]], [[3]]]), axis=1),
            [[[10, 10]], [[20]]],
        ),
    ],
)
def test_other_shapes(array, expected):
    result = ak.broadcast_arrays(array, ak.Array([10, 20]))[1]
    assert to_list(result) == expected
    assert result.type == array.type


def test_all_regular_is_right_broadcast():
    # NumPy-like right-broadcasting is unchanged
    array = ak.to_regular(ak.Array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]), axis=None)
    result = ak.broadcast_arrays(array, ak.Array([10, 20]))[1]
    assert to_list(result) == [[[10, 20], [10, 20]], [[10, 20], [10, 20]]]


def test_without_right_broadcast():
    array = ak.to_regular(ak.Array([[1, 2], [3, 4]]), axis=1)
    result = ak.broadcast_arrays(array, ak.Array([10, 20]), right_broadcast=False)[1]
    assert to_list(result) == [[10, 10], [20, 20]]
    assert str(result.type) == "2 * 2 * int64"


def test_without_left_broadcast(regular_of_var):
    with pytest.raises(ValueError, match="cannot broadcast"):
        ak.broadcast_arrays(regular_of_var, ak.Array([10, 20]), left_broadcast=False)


def test_size_zero():
    # 2 * 0 * var * int64
    array = ak.Array(
        ak.contents.RegularArray(
            ak.contents.ListOffsetArray(
                ak.index.Index64(np.array([0], dtype=np.int64)),
                ak.contents.NumpyArray(np.array([], dtype=np.int64)),
            ),
            0,
            zeros_length=2,
        )
    )
    result = ak.broadcast_arrays(array, ak.Array([10, 20]))[1]
    assert to_list(result) == [[], []]
    assert str(result.type) == "2 * 0 * var * int64"


def test_empty():
    array = ak.to_regular(ak.Array([[[1], [2, 2]], [[3], []]]), axis=1)[:0]
    result = ak.broadcast_arrays(array, ak.Array(np.array([], dtype=np.int64)))[1]
    assert to_list(result) == []
    assert str(result.type) == "0 * 2 * var * int64"


def test_option(regular_of_var):
    flat = ak.Array([10, None])
    result = ak.broadcast_arrays(regular_of_var, flat)[1]
    expected = ak.broadcast_arrays(ak.Array([[[1], [2, 2]], [[3], []]]), flat)[1]
    assert to_list(result) == to_list(expected) == [[[10], [10, 10]], None]

    flat = ak.mask(ak.Array([10, 20]), [True, True])
    result = ak.broadcast_arrays(regular_of_var, flat)[1]
    assert to_list(result) == [[[10], [10, 10]], [[20], []]]


def test_record(regular_of_var):
    result = ak.broadcast_arrays(regular_of_var, ak.Array([{"q": 1}, {"q": 2}]))[1]
    assert to_list(result) == [[[{"q": 1}], [{"q": 1}, {"q": 1}]], [[{"q": 2}], []]]


def test_typetracer(regular_of_var):
    flat = ak.Array([10, 20])
    left, right = ak.broadcast_arrays(
        ak.Array(regular_of_var.layout.to_typetracer(forget_length=True)),
        ak.Array(flat.layout.to_typetracer(forget_length=True)),
    )
    assert str(right.type) == str(left.type) == "## * 2 * var * int64"
    assert right.layout.content.length is ak._nplikes.shape.unknown_length
