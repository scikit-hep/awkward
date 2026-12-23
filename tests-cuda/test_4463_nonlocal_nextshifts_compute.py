# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import awkward as ak
from awkward._backends.cupy import CupyBackend
from awkward._backends.numpy import NumpyBackend

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")

spec = importlib.util.spec_from_file_location(
    "nonlocal_nextshifts_cases",
    Path(__file__).resolve().parents[1]
    / "tests/test_4463_nonlocal_nextshifts_compute.py",
)
contract = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = contract
spec.loader.exec_module(contract)


@pytest.mark.parametrize("case", contract.CASES)
def test_cuda_cpu_parity(case):
    args = contract.CASES[case]()
    with cp.cuda.Stream(non_blocking=True):
        gpu_args = [cp.asarray(x) if isinstance(x, np.ndarray) else x for x in args]
        assert not NumpyBackend.instance()[contract.KEY](*args).str
        kernel = CupyBackend.instance()[contract.KEY]
        assert isinstance(kernel, ak._kernels.CudaComputeKernel)
        assert kernel(*gpu_args) is None
        for actual, expected in zip(gpu_args[:3], args[:3], strict=True):
            np.testing.assert_array_equal(cp.asnumpy(actual), expected)


@pytest.mark.parametrize("function", [ak.argmin, ak.argmax, ak.argsort])
@pytest.mark.parametrize("axis", [0, 1])
def test_highlevel_nonlocal_positions(function, axis):
    source = ak.Array([[[3, 1], [2], [7, 0, 4]], [], [[5], [], [4, 9]], [[], [8, 8]]])
    with cp.cuda.Stream(non_blocking=True):
        result = function(ak.to_backend(source, "cuda"), axis=axis)
        assert ak.backend(result) == "cuda"
        assert result.to_list() == function(source, axis=axis).to_list()


@pytest.mark.parametrize("axis", [0, 1])
def test_top_k_nonlocal_positions(axis):
    source = ak.Array([[[3, 1], [2], [7, 0, 4]], [], [[5], [], [4, 9]], [[], [8, 8]]])
    with cp.cuda.Stream(non_blocking=True):
        result = ak.top_k_indices(ak.to_backend(source, "cuda"), 2, axis=axis)
        assert result.to_list() == ak.top_k_indices(source, 2, axis=axis).to_list()
