# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import awkward as ak


def test_purelist_depth_list_of_mixed_depth_union():
    union = ak.Array([1, [2, 3]])
    assert union.layout.purelist_depth == -1

    list_of_union = ak.Array([[1, [2, 3]], [4]])
    assert list_of_union.layout.purelist_depth == -1
    assert list_of_union.layout.form.purelist_depth == -1

    nested = ak.Array([1, [[2, [3]]]])
    assert nested.layout.purelist_depth == -1
    assert nested.layout.form.purelist_depth == -1

    regular = ak.contents.RegularArray(union.layout, 2)
    assert regular.purelist_depth == -1
    assert regular.form.purelist_depth == -1

    listarray = ak.contents.ListArray(
        ak.index.Index64([0, 1]), ak.index.Index64([1, 2]), union.layout
    )
    assert listarray.purelist_depth == -1
    assert listarray.form.purelist_depth == -1


def test_purelist_depth_list_of_equal_depth_union():
    array = ak.Array([[1, "two"], [3]])
    assert array.layout.purelist_depth == 2
    assert array.layout.form.purelist_depth == 2


def test_broadcast_arrays_union():
    a = ak.Array([1, [2, 3]])
    assert ak.broadcast_arrays(a, ak.Array([10, 20]))[1].to_list() == [10, [20, 20]]


def test_broadcast_arrays_nested_union():
    b = ak.Array([1, [[2, [3]]]])
    left, right = ak.broadcast_arrays(b, ak.Array([10, 20]))
    assert left.to_list() == [1, [[2, [3]]]]
    assert right.to_list() == [10, [[20, [20]]]]

    left, right = ak.broadcast_arrays(ak.Array([10, 20]), b)
    assert left.to_list() == [10, [[20, [20]]]]
    assert right.to_list() == [1, [[2, [3]]]]


def test_broadcast_arrays_nested_union_option():
    b = ak.Array([1, [[2, [3]]], None])
    assert ak.broadcast_arrays(b, ak.Array([10, 20, 30]))[1].to_list() == [
        10,
        [[20, [20]]],
        None,
    ]


def test_broadcast_arrays_nested_union_empty():
    b = ak.Array([1, [[2, [3]]]])[:0]
    left, right = ak.broadcast_arrays(b, ak.Array([10, 20])[:0])
    assert left.to_list() == []
    assert right.to_list() == []


def test_broadcast_arrays_regular_union():
    union = ak.concatenate([ak.Array([100]), ak.to_regular(ak.Array([[1]]))])
    assert union.layout.purelist_depth == -1
    assert union.layout.purelist_isregular

    assert ak.broadcast_arrays(union, ak.Array([10, 20]))[1].to_list() == [10, [20]]
    assert (union + ak.Array([10, 20])).to_list() == [110, [21]]


def test_broadcast_arrays_regular_of_union():
    inner = ak.concatenate([ak.Array([100, 200]), ak.to_regular(ak.Array([[1], [3]]))])
    array = ak.Array(ak.contents.RegularArray(inner.layout, 2))
    assert array.layout.purelist_depth == -1

    # #4627 left-broadcasts each scalar into its corresponding regular row,
    # including the list branch of this mixed-depth union (#4625).
    left, right = ak.broadcast_arrays(array, ak.Array([10, 20]))
    assert left.to_list() == [[100, 200], [[1], [3]]]
    assert right.to_list() == [[10, 10], [[20], [20]]]
