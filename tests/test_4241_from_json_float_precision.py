# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import json

import pytest

import awkward as ak

VALUE = -2.1396521051171254e78
TEXT = "[-2.1396521051171254e+78]"


def test_to_json_writes_the_shortest_roundtrip_text():
    assert ak.to_json(ak.Array([VALUE])) == TEXT
    assert json.loads(TEXT)[0] == VALUE


def test_schemaless_from_json_reads_the_exact_double():
    assert float(ak.from_json(TEXT)[0]) == VALUE


def test_schema_from_json_reads_the_exact_double():
    schema = {"type": "array", "items": {"type": "number"}}
    assert float(ak.from_json(TEXT, schema=schema)[0]) == VALUE


@pytest.mark.parametrize("line_delimited", [False, True])
def test_repeated_roundtrips_do_not_drift(line_delimited):
    value = VALUE
    for _ in range(5):
        text = ak.to_json(ak.Array([value]), line_delimited=line_delimited)
        value = float(ak.from_json(text, line_delimited=line_delimited)[0])

    assert value == VALUE
