# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from awkward._connect.cuda._segment_hint import (
    known_segment_size,
    regular_segment_size,
    segmented_reduce,
)


class DeviceOffsets:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.int64)
        self.dtype = self.values.dtype
        self.itemsize = self.values.itemsize
        self.strides = self.values.strides
        self.data = SimpleNamespace(ptr=self.values.ctypes.data)
        self.reads = 0

    def __getitem__(self, index):
        self.reads += 1
        return DeviceOffsets(self.values[index])

    def __sub__(self, other):
        return self.values - other.values


@pytest.mark.parametrize("hint", [None, 0, 32, 1024])
@pytest.mark.parametrize("known", [False, True])
def test_regular_metadata_or_device_fallback(hint, known):
    offsets = DeviceOffsets([0, 4, 8, 12])
    start, stop = offsets[:-1], offsets[1:]
    calls = []
    context = regular_segment_size(offsets, 3, 4) if known else nullcontext()
    with context:
        for _ in range(5):
            assert (
                segmented_reduce(
                    lambda **kw: calls.append(kw) or "result",
                    start_offsets_in=start,
                    end_offsets_in=stop,
                    num_segments=3,
                    max_segment_size=hint,
                )
                == "result"
            )
    assert [call["max_segment_size"] for call in calls] == [
        4 if hint is None else hint
    ] * 5
    assert start.reads == stop.reads == (5 if hint is None and not known else 0)
    assert known_segment_size(start, stop, 3) is None


def test_fallback_uses_only_declared_bins_and_observes_mutation():
    offsets = DeviceOffsets([0, 1, 3, 100])
    start, stop = offsets[:-1], offsets[1:]
    for expected in [2, 3]:
        assert (
            segmented_reduce(
                lambda **kw: kw["max_segment_size"],
                start_offsets_in=start,
                end_offsets_in=stop,
                num_segments=2,
            )
            == expected
        )
        offsets.values[2] = 4


def test_hint_does_not_escape_nested_scope_or_failed_invocation():
    offsets = DeviceOffsets([0, 2, 4])
    other = DeviceOffsets([0, 7, 14])
    start, stop = offsets[:-1], offsets[1:]
    with pytest.raises(RuntimeError, match="launch failed"):
        with regular_segment_size(offsets, 2, 2):
            assert known_segment_size(start, stop, 2) == 2
            assert known_segment_size(start, stop, 1) is None
            assert known_segment_size(None, stop, 2) is None
            assert known_segment_size(start, None, 2) is None
            assert known_segment_size(object(), object(), 2) is None
            assert known_segment_size(other[:-1], other[1:], 2) is None
            assert known_segment_size(stop, start, 2) is None
            with regular_segment_size(other, 2, 7):
                assert known_segment_size(start, stop, 2) is None
                assert known_segment_size(other[:-1], other[1:], 2) == 7
            assert known_segment_size(start, stop, 2) == 2
            raise RuntimeError("launch failed")
    assert known_segment_size(start, stop, 2) is None


@pytest.mark.parametrize("count", [0, 1])
def test_missing_or_iterator_offsets_keep_optional_hint(count):
    for start, stop in [(None, None), (object(), object())]:
        assert (
            segmented_reduce(
                lambda **kw: kw["max_segment_size"],
                start_offsets_in=start,
                end_offsets_in=stop,
                num_segments=count,
            )
            is None
        )


def test_zero_width_regular_segments():
    offsets = DeviceOffsets([0, 0, 0])
    start, stop = offsets[:-1], offsets[1:]
    with regular_segment_size(offsets, 2, 0):
        assert known_segment_size(start, stop, 2) == 0
        assert (
            segmented_reduce(
                lambda **kw: kw["max_segment_size"],
                start_offsets_in=start,
                end_offsets_in=stop,
                num_segments=2,
            )
            == 0
        )
        assert start.reads == stop.reads == 0


@pytest.mark.thread_unsafe
def test_regular_numeric_caller_supplies_exact_size(monkeypatch):
    import awkward as ak
    import awkward._connect.cuda._segment_hint as hints
    from awkward._backends.numpy import NumpyBackend

    calls = []

    def capture(offsets, count, size):
        calls.append((offsets.copy(), count, size))
        return nullcontext()

    # Exercise the caller with real layout traversal and CPU kernels. Only
    # select its CUDA hint branch; no GPU execution is claimed by this test.
    monkeypatch.setattr(NumpyBackend, "name", "cuda")
    monkeypatch.setattr(hints, "regular_segment_size", capture)
    array = ak.Array(ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(6)), 2))
    assert ak.sum(array, axis=-1).to_list() == [1, 5, 9]
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], [0, 2, 4, 6])
    assert calls[0][1:] == (3, 2)


@pytest.mark.thread_unsafe
def test_default_dispatch_binds_current_compute_implementation(monkeypatch):
    import sys

    compute = SimpleNamespace(_segmented_reduce_raw=lambda **kwargs: "first")
    monkeypatch.setitem(sys.modules, "awkward._connect.cuda._compute", compute)
    assert segmented_reduce(num_segments=0) == "first"
    compute._segmented_reduce_raw = lambda **kwargs: "second"
    assert segmented_reduce(num_segments=0) == "second"


@pytest.mark.thread_unsafe
def test_compute_module_exports_raw_reduction(monkeypatch):
    import importlib.util
    import sys
    from pathlib import Path
    from types import ModuleType

    import awkward as ak
    from awkward._nplikes.cupy import Cupy

    calls = []

    def raw_reduce(**kwargs):
        calls.append(kwargs)
        return "launched"

    compute = ModuleType("cuda.compute")
    for name in (
        "CountingIterator",
        "DiscardIterator",
        "OpKind",
        "TransformIterator",
        "ZipIterator",
        "inclusive_scan",
        "reduce_into",
        "select",
        "unary_transform",
    ):
        setattr(compute, name, object())
    compute.segmented_reduce = raw_reduce
    cuda = ModuleType("cuda")
    cuda.__path__ = []
    mlir = ModuleType("numba_cuda_mlir")
    mlir.cuda = SimpleNamespace(jit=lambda **kwargs: lambda function: function)
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.compute", compute)
    monkeypatch.setitem(sys.modules, "numba_cuda_mlir", mlir)
    stream = SimpleNamespace(ptr=7)
    cupy = SimpleNamespace(
        ndarray=np.ndarray,
        cuda=SimpleNamespace(get_current_stream=lambda: stream),
    )
    monkeypatch.setattr(Cupy, "instance", lambda: SimpleNamespace(_module=cupy))
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    spec = importlib.util.spec_from_file_location(
        "awkward._connect.cuda._compute", source
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module._segmented_reduce_raw is raw_reduce
    assert module.segmented_reduce(num_segments=0) == "launched"
    # Module-level launches default to the caller's current CuPy stream.
    (call,) = calls
    assert call.pop("stream").__cuda_stream__() == (0, 7)
    assert call == {"num_segments": 0, "max_segment_size": None}
