# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import datetime

import awkward as ak


def test_to_layout_datetime_scalar():
    value = datetime.datetime(2026, 12, 14, 12, 30)
    layout = ak.to_layout(value)
    assert layout.dtype == "datetime64[us]"
    assert layout.to_list() == [value]
