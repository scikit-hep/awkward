# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Host execution of actual CUDA orchestration, not a GPU compilation test."""

import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.cupy import Cupy
from tests.test_4595_nonzero_listoffset_sorting import CASES

pytestmark = pytest.mark.thread_unsafe


@pytest.fixture
def compute(monkeypatch):
    reads = []
    launches = []

    class Summary(np.ndarray):
        def get(self):
            reads.append(self.copy())
            return np.asarray(self)

    class HostCupy:
        cuda = SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=123))

        def __getattr__(self, name):
            return getattr(np, name)

        def stack(self, values):
            return np.stack(values).view(Summary)

        def subtract(self, left, right, *, out=None, dtype):
            assert dtype == np.int64
            if out is not None:
                assert left.dtype == out.dtype == np.int64
            return np.subtract(left, right, out=out, dtype=dtype)

        def repeat(self, values, repeats):
            # Unlike NumPy's explicit cast below, CuPy refuses uint64 counts.
            assert repeats.dtype == np.int64
            # NumPy requires native-width repeat counts on 32-bit platforms;
            # CuPy accepts the int64 segment sizes used by this implementation.
            return np.repeat(values, np.asarray(repeats, dtype=np.intp))

    cuda = ModuleType("cuda")
    cuda.__path__ = []
    cc = ModuleType("cuda.compute")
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
        "segmented_reduce",
    ):
        setattr(cc, name, object())
    cc.SortOrder = SimpleNamespace(ASCENDING=True, DESCENDING=False)

    def sort(**kwargs):
        assert kwargs["stream"].__cuda_stream__() == (0, 123)
        launches.append(kwargs)
        keys = kwargs["d_in_keys"]
        values = kwargs["d_in_values"]
        # Model CCCL output only being defined inside the declared segments.
        kwargs["d_out_keys"][:] = -777
        if values is not None:
            kwargs["d_out_values"][:] = -777
        for start, stop in zip(
            kwargs["start_offsets_in"], kwargs["end_offsets_in"], strict=True
        ):
            order = sorted(
                range(start, stop), key=lambda i: keys[i], reverse=not kwargs["order"]
            )
            kwargs["d_out_keys"][start:stop] = keys[order]
            if values is not None:
                kwargs["d_out_values"][start:stop] = values[order]

    cc.segmented_sort = sort
    mlir = ModuleType("numba_cuda_mlir")
    mlir.cuda = SimpleNamespace(jit=lambda **kwargs: lambda function: function)
    monkeypatch.setitem(sys.modules, "cuda", cuda)
    monkeypatch.setitem(sys.modules, "cuda.compute", cc)
    monkeypatch.setitem(sys.modules, "numba_cuda_mlir", mlir)
    monkeypatch.setattr(Cupy, "instance", lambda: SimpleNamespace(_module=HostCupy()))
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    spec = importlib.util.spec_from_file_location("offset_origin_compute", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, reads, launches


@pytest.mark.parametrize("offset_dtype", [np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("op", ["sort", "argsort"])
@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("offsets,count", [*CASES, ([], 0), ([0, 2, 2, 5], 4)])
def test_device_orchestration_preserves_uncovered_regions(
    compute, op, ascending, offsets, count, offset_dtype
):
    module, reads, launches = compute
    data = np.array([99, 88, 3, 1, 4, 2, 777], dtype=np.int64)
    output = np.full(9, -999, dtype=np.int64)
    expected = output.copy()
    if op == "argsort":
        expected[:6] = np.arange(6)
    else:
        covered = offsets[count - 1] if count else 0
        expected[:covered] = data[:covered]
    for start, stop in itertools.pairwise(offsets[:count]):
        order = sorted(range(start, stop), key=lambda i: data[i], reverse=not ascending)
        expected[start:stop] = [data[i] if op == "sort" else i - start for i in order]
    function = module.segmented_sort if op == "sort" else module.segmented_argsort
    boundaries = np.array(offsets, dtype=offset_dtype)
    function(output, data, 6, boundaries, count, ascending, True)
    np.testing.assert_array_equal(output, expected)
    assert len(reads) == int(count > 0)
    assert len(launches) == int(count > 1 and offsets[count - 1] > offsets[0])
    for launch in launches:
        for name in ("start_offsets_in", "end_offsets_in"):
            assert launch[name].dtype == offset_dtype
            assert np.shares_memory(launch[name], boundaries)


@pytest.mark.parametrize("offset_dtype", [np.int32, np.uint32, np.int64, np.uint64])
@pytest.mark.parametrize("op", ["sort", "argsort"])
@pytest.mark.parametrize(
    "offsets", [[2, 1], [2, 7], [2, -1], [2, 2**63], [2, 2**64 - 1]]
)
def test_invalid_nonzero_origin_rejects_before_writes(
    compute, op, offsets, offset_dtype
):
    module, reads, launches = compute
    output = np.full(9, -999, dtype=np.int64)
    limits = np.iinfo(offset_dtype)
    if any(value < limits.min or value > limits.max for value in offsets):
        pytest.skip("case cannot be represented by this offset dtype")
    function = module.segmented_sort if op == "sort" else module.segmented_argsort
    with pytest.raises(ValueError, match="offsets"):
        function(
            output,
            np.arange(6),
            6,
            np.array(offsets, dtype=offset_dtype),
            2,
            True,
            True,
        )
    np.testing.assert_array_equal(output, np.full(9, -999))
    assert len(reads) == 1
    assert not launches
