# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

INPUTS = [
    pytest.param([None, None], [None, None], id="all-none"),
    pytest.param([1.0, None], [None, 2.0], id="no-pairs"),
    pytest.param([[], []], [[], []], id="empty-lists"),
    pytest.param([], [], id="empty"),
]


@pytest.mark.parametrize("func", [ak.covar, ak.corr])
@pytest.mark.parametrize(("x", "y"), INPUTS)
def test_covar_corr(func, x, y):
    assert func(ak.Array(x), ak.Array(y), axis=None, mask_identity=True) is None


@pytest.mark.parametrize("func", [ak.covar, ak.corr])
@pytest.mark.parametrize(("x", "y"), INPUTS)
def test_covar_corr_weighted(func, x, y):
    weight = ak.ones_like(ak.Array(x), dtype=np.float64)
    assert func(ak.Array(x), ak.Array(y), weight, axis=None, mask_identity=True) is None


@pytest.mark.parametrize("func", [ak.covar, ak.corr])
@pytest.mark.parametrize(("x", "y"), INPUTS)
def test_covar_corr_keepdims(func, x, y):
    x, y = ak.Array(x), ak.Array(y)
    expected = [None]
    for _ in range(x.ndim - 1):
        expected = [expected]
    result = func(x, y, axis=None, keepdims=True, mask_identity=True)
    assert result.to_list() == expected


@pytest.mark.parametrize("func", [ak.covar, ak.corr])
@pytest.mark.parametrize(("x", "y"), [p for p in INPUTS if p.id != "no-pairs"])
def test_covar_corr_no_mask_identity(func, x, y):
    assert np.isnan(func(ak.Array(x), ak.Array(y), axis=None, mask_identity=False))


@pytest.mark.parametrize(("x", "y"), INPUTS)
def test_linear_fit(x, y):
    assert (
        ak.linear_fit(ak.Array(x), ak.Array(y), axis=None, mask_identity=True) is None
    )


@pytest.mark.parametrize(("x", "y"), INPUTS)
def test_linear_fit_weighted(x, y):
    weight = ak.ones_like(ak.Array(x), dtype=np.float64)
    assert (
        ak.linear_fit(ak.Array(x), ak.Array(y), weight, axis=None, mask_identity=True)
        is None
    )


def test_with_values():
    x = ak.Array([[1.0, None], [], [2.0, 3.0]])
    y = ak.Array([[1.0, None], [], [3.0, 5.0]])
    assert ak.covar(x, y, axis=None, mask_identity=True) == pytest.approx(4.0 / 3.0)
    assert ak.corr(x, y, axis=None, mask_identity=True) == pytest.approx(1.0)
    fit = ak.linear_fit(x, y, axis=None, mask_identity=True)
    assert fit.intercept == pytest.approx(-1.0)
    assert fit.slope == pytest.approx(2.0)


def test_axis_1():
    x = ak.Array([[None], [], [1.0, 2.0]])
    y = ak.Array([[None], [], [1.0, 3.0]])
    assert ak.covar(x, y, axis=1, mask_identity=True).to_list() == [None, None, 0.5]
    assert ak.corr(x, y, axis=1, mask_identity=True).to_list() == [
        None,
        None,
        pytest.approx(1.0),
    ]
    fit = ak.linear_fit(x, y, axis=1, mask_identity=True)
    assert fit.slope.to_list() == [None, None, pytest.approx(2.0)]
