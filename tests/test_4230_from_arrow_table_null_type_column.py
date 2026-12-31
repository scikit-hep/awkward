# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak

pyarrow = pytest.importorskip("pyarrow")


def test_toplevel_unknown():
    array = ak.Array(ak.contents.EmptyArray())
    table = ak.to_arrow_table(array)
    assert not table.schema.field(0).nullable

    result = ak.from_arrow(table)
    assert result.type == array.type
    assert result.to_list() == []


def test_toplevel_unknown_from_schema():
    array = ak.Array(ak.contents.EmptyArray())
    table = ak.to_arrow_table(array)
    form = ak.from_arrow_schema(table.schema)
    assert form == ak.forms.EmptyForm()


def test_toplevel_option_unknown():
    array = ak.Array([None])[0:0]
    result = ak.from_arrow(ak.to_arrow_table(array))
    assert result.type == array.type
    assert str(result.type) == "0 * ?unknown"


def test_record_field_unknown():
    array = ak.Array(
        ak.contents.RecordArray([ak.contents.EmptyArray()], ["x"], length=0)
    )
    result = ak.from_arrow(ak.to_arrow_table(array))
    assert result.type == array.type
    assert str(result.type) == "0 * {x: unknown}"


def test_list_of_unknown_empty():
    array = ak.Array([[], []])[0:0]
    result = ak.from_arrow(ak.to_arrow_table(array))
    assert result.type == array.type
    assert str(result.type) == "0 * var * unknown"


def test_list_of_unknown_empty_matches_nonempty():
    array = ak.Array([[], []])
    table = ak.to_arrow_table(array)
    nonempty = ak.from_arrow(table)
    empty = ak.from_arrow(table.slice(0, 0))
    assert nonempty.type.content == empty.type.content
    assert nonempty.to_list() == [[], []]
    assert empty.to_list() == []


def test_list_of_option_unknown_empty():
    array = ak.Array([[None], []])[0:0]
    result = ak.from_arrow(ak.to_arrow_table(array))
    assert result.type == array.type
    assert str(result.type) == "0 * var * ?unknown"
