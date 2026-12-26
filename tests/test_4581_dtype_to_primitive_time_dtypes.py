# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import importlib.metadata

import numpy as np
import pytest
from packaging.version import parse as parse_version

from awkward.types.numpytype import dtype_to_primitive


def test_time_dtypes_with_equal_hashes():
    assert dtype_to_primitive(np.dtype("m8[3000ps]")) == "timedelta64[3000ps]"
    assert dtype_to_primitive(np.dtype("m8[3ns]")) == "timedelta64[3ns]"
    assert dtype_to_primitive(np.dtype("M8[s]")) == "datetime64[s]"


def test_time_dtype_with_zero_multiplier():
    numpy_version = parse_version(importlib.metadata.version("numpy"))
    # NumPy 2.6 rejects a zero unit multiplier (".dev0" includes pre-releases)
    if numpy_version >= parse_version("2.6.0.dev0"):
        with pytest.raises(TypeError, match="Invalid datetime metadata"):
            np.dtype("M8[0s]")
    else:
        assert dtype_to_primitive(np.dtype("M8[0s]")) == "datetime64[0s]"
