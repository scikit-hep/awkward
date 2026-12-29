# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import weakref

import numpy as np
import pytest

from awkward.prettyprint import Formatter


@pytest.mark.parametrize("precision", [1, 3, 8])
def test_default_numeric_formatting_releases_formatter(precision):
    formatter = Formatter(precision=precision)
    values = [np.float32(1.25), np.float64(-3.5), np.complex128(1.25 - 3.5j)]
    assert [formatter(value) for value in values] == [
        f"{values[0]:.{precision}g}",
        f"{values[1]:.{precision}g}",
        f"{values[2].real:.{precision}g}+{values[2].imag:.{precision}g}j",
    ]
    reference = weakref.ref(formatter)
    enabled = gc.isenabled()
    gc.disable()
    try:
        del formatter
        assert reference() is None
    finally:
        if enabled:
            gc.enable()


@pytest.mark.parametrize(
    "kind", ["float", "float_kind", "complexfloat", "complex_kind"]
)
def test_custom_numeric_formatters_remain_preferred(kind):
    formatter = Formatter({kind: lambda value: "custom"})
    value = np.float64(1.25) if kind.startswith("float") else np.complex128(1.25j)
    assert formatter(value) == "custom"
