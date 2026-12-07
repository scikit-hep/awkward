# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import os
import sys

import pytest

import awkward as ak

_AWKWARD_SRC = os.path.dirname(ak.__file__) + os.sep
_original_array_interface = ak.index.Index.__array_interface__


@property
def _strict_array_interface(self):
    # See #2749 and #2751: internal code must not call asarray(index), which
    # goes through __array_interface__ and fails on placeholder buffers.
    # Use index.data instead. Tests themselves may still call np.asarray(index).
    frame = sys._getframe(1)
    if frame.f_code.co_filename.startswith(_AWKWARD_SRC):
        raise AssertionError(
            "internal use of Index.__array_interface__ at "
            f"{frame.f_code.co_filename}:{frame.f_lineno}; use index.data"
        )
    return _original_array_interface.fget(self)


@pytest.fixture(autouse=True, scope="session")
def _no_internal_index_array_interface():
    ak.index.Index.__array_interface__ = _strict_array_interface
    yield
    ak.index.Index.__array_interface__ = _original_array_interface
