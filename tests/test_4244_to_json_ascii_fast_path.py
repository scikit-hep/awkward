# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import io
import json

import pytest

import awkward as ak


@pytest.mark.parametrize("line_delimited", [False, True])
@pytest.mark.parametrize("write_file", [False, True])
def test_ascii_characters_and_del_are_escaped(line_delimited, write_file):
    values = [chr(code) for code in range(128)]
    expected = (
        "".join(json.dumps(value, ensure_ascii=True) + "\n" for value in values)
        if line_delimited
        else json.dumps(values, ensure_ascii=True, separators=(",", ":"))
    )
    stream = io.StringIO() if write_file else None
    actual = ak.to_json(ak.Array(values), stream, line_delimited=line_delimited)
    assert (stream.getvalue() if stream is not None else actual) == expected


@pytest.mark.parametrize("text", ["plain ASCII", "é", "\x7f", "💀", "\\udc80"])
def test_record_keys_and_values_keep_their_encoding(text):
    array = ak.Array([{text: text}])
    expected = json.dumps([{text: text}], ensure_ascii=True, separators=(",", ":"))
    assert ak.to_json(array) == expected


def test_numeric_array_and_empty_array():
    assert ak.to_json(ak.Array([[1.0, 2.5], [], [-3.0]])) == "[[1.0,2.5],[],[-3.0]]"
    assert ak.to_json(ak.Array([])) == "[]"
