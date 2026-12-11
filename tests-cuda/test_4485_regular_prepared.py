# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import importlib.util
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest

import awkward as ak
from awkward._backends.cupy import CupyBackend

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")

spec = importlib.util.spec_from_file_location(
    "regular_prepared_contract",
    Path(__file__).resolve().parents[1] / "tests/test_4485_regular_prepared.py",
)
contract = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = contract
spec.loader.exec_module(contract)


@pytest.mark.parametrize("name,case", contract.cases())
def test_cuda_spec_parity_and_tail(name, case):
    arguments, expected = [], []
    for arg in contract.SPECS[name]["specializations"][0]["args"]:
        key = arg["name"]
        if "List[" in arg["type"]:
            value = (
                np.full(len(case["outputs"][key]) + 8, 123456, dtype=np.int64)
                if arg["dir"] == "out"
                else np.asarray(case["inputs"][key], dtype=np.int64)
            )
            arguments.append(cp.asarray(value))
            expected.append(value.copy())
        else:
            arguments.append(case["inputs"][key])
            expected.append(case["inputs"][key])
    reference = {}
    exec(contract.SPECS[name]["definition"], reference)
    reference[name](*expected)
    key = (
        name,
        *(value.dtype.type for value in arguments if isinstance(value, cp.ndarray)),
    )
    assert CupyBackend.instance()[key](*arguments) is None
    for actual, wanted in zip(arguments, expected, strict=True):
        if isinstance(actual, cp.ndarray):
            np.testing.assert_array_equal(actual.get(), wanted)


def test_reuse_on_nonblocking_streams_and_parameter_changes(monkeypatch):
    from awkward._connect.cuda import _regular_prepared as prepared

    prepared._setup.cache_clear()
    streams = (cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True))
    buffers = []
    for stream in streams:
        with stream:
            source = cp.asarray([2, 0, 1, 999], dtype=cp.int64)
            out = cp.full(32, 123, dtype=cp.int64)
            adv = cp.full(32, 123, dtype=cp.int64)
            prepared.carry(out, source, 3, 4)
            prepared.next_array(out, adv, source, 2, 3, 4)
            prepared.next_range(out, 3, -1, 2, 4, 3)
            buffers.append((source, out, adv))
        stream.synchronize()
    assert prepared._setup.cache_info().misses == 6

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "warmed operations must not allocate arrays, upload or rebuild"
        )

    monkeypatch.setattr(prepared.cp, "empty", forbidden)
    monkeypatch.setattr(prepared.cp, "asarray", forbidden)
    monkeypatch.setattr(prepared, "make_unary_transform", forbidden)
    monkeypatch.setattr(prepared, "make_op_adapter", forbidden)
    # Interleave submissions, including parameter changes while previous work
    # remains queued. Each stream owns its parameter state and update ordering.
    for width in (7, 2, 9, 4):
        for i, stream in enumerate(streams):
            with stream:
                source, out, adv = buffers[i]
                size = width + i
                prepared.next_array(out, adv, source, 2, 3, size)
                prepared.next_range(out, size - 1, -1, 2, size, 3)
    for i, stream in enumerate(streams):
        stream.synchronize()
        size = 4 + i
        np.testing.assert_array_equal(
            buffers[i][1][:6].get(),
            [size - 1, size - 2, size - 3, 2 * size - 1, 2 * size - 2, 2 * size - 3],
        )
    assert prepared._setup.cache_info().misses == 6


def test_cached_transforms_release_caller_buffers():
    from awkward._connect.cuda import _regular_prepared as prepared

    with cp.cuda.Stream(non_blocking=True) as stream:
        source = cp.arange(3, dtype=cp.int64)
        out = cp.empty(24, dtype=cp.int64)
        advanced = cp.empty(24, dtype=cp.int64)
        refs = [weakref.ref(x) for x in (source, out, advanced)]
        prepared.next_array(out, advanced, source, 2, 3, 8)
        stream.synchronize()
        del source, out, advanced
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_public_regular_slicing_keeps_eager_bounds_boundary():
    cpu = ak.Array(ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(32)), 8))
    with cp.cuda.Stream(non_blocking=True):
        gpu = ak.to_backend(cpu, "cuda")
        for values in ([0, -1, 2], [7, 1], [0, 8, 2]):
            selector = ak.to_backend(ak.Array(values), "cuda")
            if 8 in values:
                with pytest.raises(IndexError, match="index out of range"):
                    gpu[:, selector]
            else:
                assert ak.to_list(gpu[:, selector]) == ak.to_list(cpu[:, values])
