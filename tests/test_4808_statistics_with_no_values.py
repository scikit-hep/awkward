# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

empty = ak.Array(np.array([], dtype=np.float64))
missing = ak.Array([None, None])
values = ak.Array([1.0, 2.0])


@pytest.mark.parametrize("function", [ak.covar, ak.corr, ak.linear_fit])
@pytest.mark.parametrize(
    ("x", "y"),
    [
        (empty, empty),
        (missing, missing),
        (values, missing),
        (ak.Array([1.0, None]), ak.Array([None, 2.0])),
    ],
    ids=["empty", "missing", "y-missing", "no-pairs"],
)
def test_mask_identity(function, x, y):
    assert function(x, y, axis=None, mask_identity=True) is None
    assert function(x, y, weight=x * 0 + 1, axis=None, mask_identity=True) is None


def test_with_values():
    y = ak.Array([1.0, 3.0])
    assert ak.covar(values, y, axis=None, mask_identity=True) == pytest.approx(0.5)
    assert ak.corr(values, y, axis=None, mask_identity=True) == pytest.approx(1.0)
    fit = ak.linear_fit(values, y, axis=None, mask_identity=True)
    assert fit.slope == pytest.approx(2.0)
    assert fit.intercept == pytest.approx(-1.0)
