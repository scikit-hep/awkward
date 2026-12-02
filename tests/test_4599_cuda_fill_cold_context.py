# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from types import SimpleNamespace

import numpy as np
import pytest

from tests import test_4503_indexedarray_fill_runtime_base as runtime_base

pytestmark = pytest.mark.thread_unsafe


@pytest.fixture
def implementation(monkeypatch):
    return runtime_base.implementation.__wrapped__(monkeypatch)


def test_cold_thread_initializes_context_before_cache_lookup(
    implementation, monkeypatch
):
    namespace, array, events = implementation
    cp = namespace["cp"]
    state = SimpleNamespace(context=0)
    initialized = []
    monkeypatch.setattr(cp.cuda.driver, "ctxGetCurrent", lambda: state.context)

    def set_device(device):
        initialized.append(device)
        state.context = 42

    monkeypatch.setattr(cp.cuda.runtime, "setDevice", set_device, raising=False)
    original_empty = cp.empty

    def empty(*args, **kwargs):
        # CuPy allocation attaches the primary context on a previously cold
        # thread. A lookup performed before allocation must not cache key 0.
        state.context = 42
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(cp, "empty", empty)
    source = np.arange(3, dtype=np.int64).view(array)
    for base in (7, 11):
        output = np.full(3, 99, dtype=np.int64).view(array)
        namespace["fill"](output, 0, source, 3, base)
        np.testing.assert_array_equal(output, np.arange(3) + base)
    assert namespace["_setup"].cache_info().currsize == 1
    assert events.count("allocate") == 1
    assert initialized == [0]


def test_existing_context_is_not_replaced(implementation, monkeypatch):
    namespace, array, events = implementation
    cp = namespace["cp"]

    def forbidden(device):
        raise AssertionError("do not replace an active context with the primary one")

    monkeypatch.setattr(cp.cuda.runtime, "setDevice", forbidden, raising=False)
    source = np.arange(3, dtype=np.int64).view(array)
    output = np.zeros(3, dtype=np.int64).view(array)
    for context in (42, 84, 42):
        monkeypatch.setattr(
            cp.cuda.driver, "ctxGetCurrent", lambda context=context: context
        )
        namespace["fill"](output, 0, source, 3, 7)
    assert namespace["_setup"].cache_info().currsize == 2
    assert events.count("allocate") == 2
