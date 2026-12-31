# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import datetime

import pytest

import awkward as ak

dt = datetime.datetime(2026, 12, 14, 12, 30)


def test_compare_with_datetime_scalar():
    array = ak.Array([[dt, dt + datetime.timedelta(hours=1)], []])
    assert (array == dt).to_list() == [[True, False], []]
    assert (array > dt).to_list() == [[False, True], []]


def test_compare_typetracer_with_datetime_scalar():
    array = ak.Array(ak.to_layout([[dt], []]).to_typetracer(forget_length=True))
    assert str((array == dt).type) == "## * var * bool"


def test_unsupported_scalar_raises_numpy_error():
    with pytest.raises(TypeError, match="unsupported operand"):
        ak.Array([1.5]) + object()
