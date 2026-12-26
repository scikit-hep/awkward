# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import awkward as ak

record = ak.Array(
    [[{"x": 1.0, "y": 10.0}, {"x": 2.0, "y": 20.0}, {"x": 3.0, "y": 30.0}]]
)
new_field = ak.Array([[100.0, None, 300.0]])


def test_plain_record_keeps_the_option_on_the_new_field():
    array = record[:]
    array["r"] = new_field

    assert str(array.type) == "1 * var * {x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


def test_masked_record_keeps_the_option_on_the_new_field():
    array = ak.mask(record, ak.Array([[True, True, True]]))
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]

    array["r"] = new_field

    assert str(array.type) == "1 * var * ?{x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


def test_record_behind_a_nullable_index_keeps_its_own_fields():
    index = ak.pad_none(ak.Array([[0, 1, 2]]), 4, axis=1)
    index = index[ak.local_index(ak.Array([[0, 1, 2]]))]
    array = record[index]
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]

    array["r"] = new_field

    assert str(array.type) == "1 * var * ?{x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]


def test_record_behind_an_unmasked_array_keeps_its_own_fields():
    layout = record.layout
    array = ak.Array(
        ak.contents.ListOffsetArray(
            layout.offsets, ak.contents.UnmaskedArray(layout.content)
        )
    )
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]

    array["r"] = new_field

    assert str(array.type) == "1 * var * ?{x: float64, y: float64, r: ?float64}"
    assert ak.to_list(array.y) == [[10.0, 20.0, 30.0]]
    assert ak.to_list(array.r) == [[100.0, None, 300.0]]
