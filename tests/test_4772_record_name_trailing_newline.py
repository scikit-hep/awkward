import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("name", ["n\n", "n\r\n", "\n", "n\nx", "n"])
def test_field_name_roundtrip(name):
    t = ak.types.RecordType([ak.types.NumpyType("bool")], [name])
    printed = str(t)
    again = ak.types.from_datashape(printed, highlevel=False)
    assert again.is_equal_to(t, all_parameters=True)


def test_field_name_trailing_newline_quoted():
    t = ak.types.from_datashape('{"n\\n": bool}', highlevel=False)
    assert str(t) == '{"n\\n": bool}'


def test_array_type_trailing_newline_quoted():
    array = ak.Array(
        ak.contents.RecordArray([ak.contents.NumpyArray(np.array([True]))], ["n\n"])
    )
    assert str(array.type) == '1 * {"n\\n": bool}'


@pytest.mark.parametrize("name", ["n\n", "n\r\n", "\n", "n"])
def test_record_name_roundtrip(name):
    t = ak.types.RecordType(
        [ak.types.NumpyType("bool")], ["x"], parameters={"__record__": name}
    )
    printed = str(t)
    again = ak.types.from_datashape(printed, highlevel=False)
    assert again.is_equal_to(t, all_parameters=True)


def test_record_name_trailing_newline_quoted():
    t = ak.types.RecordType(
        [ak.types.NumpyType("bool")], ["x"], parameters={"__record__": "n\n"}
    )
    assert str(t) == 'struct[{x: bool}, parameters={"__record__": "n\\n"}]'


def test_tuple_record_name_trailing_newline_quoted():
    t = ak.types.RecordType(
        [ak.types.NumpyType("bool")], None, parameters={"__record__": "n\n"}
    )
    printed = str(t)
    assert printed == 'tuple[[bool], parameters={"__record__": "n\\n"}]'
    again = ak.types.from_datashape(printed, highlevel=False)
    assert again.is_equal_to(t, all_parameters=True)


def test_repr_quotes_key_with_trailing_newline():
    array = ak.Array([{"n\n": 1}])
    assert str(array) == "[{'n\\n': 1}]"
    record = ak.Record({"n\n": 1})
    assert str(record) == "{'n\\n': 1}"
