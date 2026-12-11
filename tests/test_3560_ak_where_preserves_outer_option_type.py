# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak


def _check_consistent_with_broadcast_arrays(condition, x, y):
    result = ak.where(condition, x, y)
    c, bx, by = ak.broadcast_arrays(condition, x, y)
    assert result.type == (bx + by).type
    expected = [
        None if ci is None or (xi if ci else yi) is None else (xi if ci else yi)
        for ci, xi, yi in zip(c.tolist(), bx.tolist(), by.tolist(), strict=True)
    ]
    # The outer structure (which lists are missing) matches ak.broadcast_arrays.
    assert [r is None for r in result.tolist()] == [e is None for e in expected]
    return result


def test_issue_example():
    condition = ak.Array([None, [True], None, [False]])
    y = ak.Array([None, [1], None, [2]])
    z = ak.Array([10, 11, 12, 13])

    result = ak.where(condition, y, z)
    assert result.tolist() == [None, [1], None, [13]]
    assert str(result.type) == "4 * option[var * int64]"
    _check_consistent_with_broadcast_arrays(condition, y, z)


def test_missing_list_in_alternative():
    condition = ak.Array([[True, False], [True], [False]])
    x = ak.Array([[1, 2], None, [3]])
    y = ak.Array([[10, 20], [30], None])

    result = ak.where(condition, x, y)
    assert result.tolist() == [[1, 20], None, None]
    assert str(result.type) == "3 * option[var * int64]"
    assert result.type == (x + y).type
    _check_consistent_with_broadcast_arrays(condition, x, y)


def test_scalar_and_missing_list():
    result = ak.where(ak.Array([[]]), -999, ak.Array([None]))
    assert result.tolist() == [None]
    assert isinstance(result.type.content, ak.types.OptionType)


def test_innermost_selection_unchanged():
    # #3098: a missing value that is not selected does not mask the result.
    condition = ak.Array([[True, False, None], [False]])
    x = ak.Array([[1, None, 3], [None]])
    y = ak.Array([[None, 5, 6], [7]])
    result = ak.where(condition, x, y)
    assert result.tolist() == [[1, 5, None], [7]]
    assert str(result.type) == "2 * var * ?int64"


@pytest.mark.parametrize("backend", ["typetracer"])
def test_typetracer(backend):
    condition = ak.Array([None, [True], None, [False]])
    y = ak.Array([None, [1], None, [2]])
    z = ak.Array([10, 11, 12, 13])
    expected = ak.where(condition, y, z)
    result = ak.where(
        ak.to_backend(condition, backend),
        ak.to_backend(y, backend),
        ak.to_backend(z, backend),
    )
    assert result.layout.form == expected.layout.form
    assert str(result.type) == "4 * option[var * int64]"


def test_condition_depth():
    # A 1-D condition selects whole lists, so an unselected missing list does
    # not mask the result. A 2-D condition broadcasts first, as in
    # ak.broadcast_arrays, so the missing list masks the row.
    x = ak.Array([[1, 2], None])
    y = ak.Array([[10, 11], [12, 13]])
    assert ak.where(ak.Array([True, False]), x, y).tolist() == [[1, 2], [12, 13]]
    assert ak.where(ak.Array([[True, True], [False, False]]), x, y).tolist() == [
        [1, 2],
        None,
    ]
