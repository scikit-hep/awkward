# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT / "src/awkward/_connect/cuda"
GENERATOR = ROOT / "dev/generate-kernel-signatures.py"
KERNEL = "awkward_ListOffsetArray_reduce_nonlocal_outstartsstops_64"

# Kernels that are CPU-only by design, so the CUDA backend never requests them.
# Jagged boolean slices use array operations on CuPy instead, which were faster
# than a kernel (#4394).
CPU_ONLY_BY_DESIGN = {
    "awkward_ListOffsetArray_getitem_boolmask",
}


@pytest.fixture(scope="module")
def generator():
    pytest.importorskip("yaml")
    return runpy.run_path(str(GENERATOR))


def test_no_raw_cuda_sources_remain():
    assert not list(CUDA.rglob("*.cu"))


@pytest.fixture
def backend(monkeypatch):
    import awkward._connect.cuda
    from awkward._backends.cupy import CupyBackend

    # Stand in for cuda.compute so the dispatch table can be built without a GPU.
    class StubCompute(types.ModuleType):
        def __getattr__(self, name):
            return name

    stub = StubCompute("awkward._connect.cuda._compute")
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    monkeypatch.setattr(awkward._connect.cuda, "_compute", stub, raising=False)
    monkeypatch.setattr(awkward._connect.cuda, "import_cupy", lambda *args: None)
    return object.__new__(CupyBackend)


@pytest.mark.thread_unsafe
def test_unknown_signature_is_rejected(backend):
    with pytest.raises(KeyError, match=KERNEL):
        backend._new_kernel((KERNEL, np.float16, np.int64, np.int64))


@pytest.mark.thread_unsafe
def test_all_kernels_dispatch_to_cuda_compute(backend):
    yaml = pytest.importorskip("yaml")

    specification = yaml.safe_load((ROOT / "kernel-specification.yml").read_text())
    names = {kernel["name"] for kernel in specification["kernels"]}

    uncovered = {
        name
        for name in names
        if not backend._supports_cuda_compute(name)
        or backend._get_cuda_compute_impl(name) is None
    }
    assert uncovered == CPU_ONLY_BY_DESIGN


@pytest.mark.thread_unsafe
def test_nonlocal_ranges_generate_compute_signature(tmp_path, monkeypatch, generator):
    yaml = pytest.importorskip("yaml")
    generate = generator["kernel_signatures_cuda_py"]
    monkeypatch.setitem(generate.__globals__, "CURRENT_DIR", str(tmp_path / "dev"))
    destination = tmp_path / "src/awkward/_connect/cuda"
    destination.mkdir(parents=True)
    specification = yaml.safe_load((ROOT / "kernel-specification.yml").read_text())
    specification["kernels"] = [
        kernel for kernel in specification["kernels"] if kernel["name"] == KERNEL
    ]
    assert len(specification["kernels"]) == 1
    generate(specification)
    signatures = runpy.run_path(str(destination / "_kernel_signatures.py"))
    assert signatures["kernel_signatures"] == {
        (KERNEL, np.int64, np.int64, np.int64),
    }
