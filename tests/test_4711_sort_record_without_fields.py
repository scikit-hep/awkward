import pytest

import awkward as ak


def empty_record(length, fields=None):
    return ak.contents.RecordArray([], fields, length=length)


@pytest.mark.parametrize("fields", [None, []])
def test_flat(fields):
    array = ak.Array(empty_record(3, fields))
    result = ak.sort(array)
    assert result.type == array.type
    assert result.to_list() == array.to_list()


def test_nested_in_record():
    array = ak.Array(ak.contents.RecordArray([empty_record(3)], None))
    result = ak.sort(array)
    assert result.type == array.type
    assert result.to_list() == [((),), ((),), ((),)]


def test_nested_in_record_with_field():
    array = ak.Array(
        ak.contents.RecordArray(
            [empty_record(3), ak.contents.NumpyArray([3, 1, 2])], None
        )
    )
    result = ak.sort(array, axis=0)
    assert result.type == array.type
    assert result.to_list() == [((), 1), ((), 2), ((), 3)]


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_regular(axis):
    array = ak.Array(ak.contents.RegularArray(empty_record(4), 2))
    result = ak.sort(array, axis=axis)
    assert str(result.type) == "2 * var * ()"
    assert result.to_list() == [[(), ()], [(), ()]]


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_list_offset(axis):
    array = ak.Array(
        ak.contents.ListOffsetArray(ak.index.Index64([0, 2, 2, 3]), empty_record(3))
    )
    result = ak.sort(array, axis=axis)
    assert result.type == array.type
    assert result.to_list() == [[(), ()], [], [()]]


def test_option():
    array = ak.Array(
        ak.contents.ByteMaskedArray(
            ak.index.Index8([1, 0, 1]), empty_record(3), valid_when=True
        )
    )
    result = ak.sort(array)
    assert result.to_list() == [(), (), None]


def test_empty():
    array = ak.Array(empty_record(0))
    result = ak.sort(array)
    assert result.type == array.type
    assert result.to_list() == []
