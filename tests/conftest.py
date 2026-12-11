# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

import awkward as ak

_AWKWARD_SRC = os.path.dirname(ak.__file__) + os.sep
_NUMPY_SRC = os.path.dirname(np.__file__) + os.sep
_original_array_interface = ak.index.Index.__array_interface__
_violations: list[str] = []


@property
def _strict_array_interface(self):
    # See #2749 and #2751: internal code must not call asarray(index), which
    # goes through __array_interface__ and fails on placeholder buffers.
    # Use index.data instead. Tests themselves may still call np.asarray(index).
    # Skip NumPy's own Python frames (np.unique, np.sort, ...) to find the caller.
    frame = sys._getframe(1)
    while frame is not None and frame.f_code.co_filename.startswith(_NUMPY_SRC):
        frame = frame.f_back
    if frame is not None and frame.f_code.co_filename.startswith(_AWKWARD_SRC):
        message = (
            "internal use of Index.__array_interface__ at "
            f"{frame.f_code.co_filename}:{frame.f_lineno}; use index.data"
        )
        # Record it too: callers such as np.array_equal swallow exceptions.
        _violations.append(message)
        raise AssertionError(message)
    return _original_array_interface.fget(self)


@pytest.fixture(autouse=True, scope="session")
def _no_internal_index_array_interface():
    ak.index.Index.__array_interface__ = _strict_array_interface
    yield
    ak.index.Index.__array_interface__ = _original_array_interface


@pytest.fixture(autouse=True)
def _report_internal_index_array_interface():
    _violations.clear()
    yield
    if _violations:
        found = sorted(set(_violations))
        _violations.clear()
        pytest.fail("\n".join(found))
