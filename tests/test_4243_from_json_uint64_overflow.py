# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak

INT64_MAX = 2**63 - 1
TOO_BIG = [2**63, 2**64 - 1]


def test_int64_max_still_reads():
    assert ak.from_json(str(INT64_MAX)) == INT64_MAX
    assert ak.from_json(f"[1, {INT64_MAX}]").tolist() == [1, INT64_MAX]
    schema = {"type": "array", "items": {"type": "integer"}}
    assert ak.from_json(f"[1, {INT64_MAX}]", schema=schema).tolist() == [1, INT64_MAX]


@pytest.mark.parametrize("value", TOO_BIG)
def test_no_schema_rejects_values_above_int64(value):
    with pytest.raises(ValueError, match="does not fit in int64"):
        ak.from_json(f"[1, {value}]")


@pytest.mark.parametrize("value", TOO_BIG)
@pytest.mark.parametrize("item_type", ["integer", ["integer", "null"]])
def test_schema_integer_rejects_values_above_int64(value, item_type):
    schema = {"type": "array", "items": {"type": item_type}}
    data = f"[null, {value}]" if "null" in item_type else f"[1, {value}]"
    with pytest.raises(ValueError, match="does not fit in int64"):
        ak.from_json(data, schema=schema)


@pytest.mark.parametrize("value", TOO_BIG)
def test_schema_number_keeps_large_values_as_float(value):
    schema = {"type": "array", "items": {"type": "number"}}
    assert ak.from_json(f"[1, {value}]", schema=schema).tolist() == [1.0, float(value)]
