# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from awkward._backends.cupy import CupyBackend

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")

spec = importlib.util.spec_from_file_location(
    "utf8_contracts",
    Path(__file__).resolve().parents[1] / "tests/test_4487_utf8_compute.py",
)
contracts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contracts)


@pytest.mark.parametrize("strings", contracts.CASES)
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("origin", [0, 3])
def test_conversion(strings, dtype, origin):
    data, offsets = contracts.buffers(strings, dtype, origin)
    width = max(map(len, strings), default=0) + 2
    with cp.cuda.Stream(non_blocking=True) as stream:
        data, offsets = cp.asarray(data), cp.asarray(offsets)
        maximum = cp.full(3, 99, dtype=cp.int64)
        output = cp.full(width * len(strings) + 4, 99, dtype=cp.uint32)
        backend = CupyBackend.instance()
        assert (
            backend[
                "awkward_NumpyArray_prepare_utf8_to_utf32_padded",
                np.uint8,
                dtype,
                np.int64,
            ](data, offsets, len(offsets), maximum)
            is None
        )
        assert (
            backend[
                "awkward_NumpyArray_utf8_to_utf32_padded", np.uint8, dtype, np.uint32
            ](data, offsets, len(offsets), width, output)
            is None
        )
        stream.synchronize()
    assert maximum.get().tolist() == [width - 2, 99, 99]
    assert (
        output.get().tolist()
        == [ord(c) for x in strings for c in x + "\x00" * (width - len(x))] + [99] * 4
    )


@pytest.mark.parametrize("rows", contracts.ILL_FORMED)
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("origin", [0, 3])
def test_ill_formed(rows, dtype, origin):
    data, offsets = contracts.byte_buffers(rows, dtype, origin)
    width = max(len(contracts.bounded_reference(r)) for r in rows)
    with cp.cuda.Stream(non_blocking=True) as stream:
        maximum = cp.full(2, 99, dtype=cp.int64)
        output = cp.full(width * len(rows) + 2, 99, dtype=cp.uint32)
        backend = CupyBackend.instance()
        data, offsets = cp.asarray(data), cp.asarray(offsets)
        backend[
            "awkward_NumpyArray_prepare_utf8_to_utf32_padded",
            np.uint8,
            dtype,
            np.int64,
        ](data, offsets, len(offsets), maximum)
        error = backend[
            "awkward_NumpyArray_utf8_to_utf32_padded", np.uint8, dtype, np.uint32
        ](data, offsets, len(offsets), width, output)
        assert error is None
        stream.synchronize()
    assert maximum.get().tolist() == [width, 99]
    assert output.get().tolist() == [*contracts.expected_padded(rows, width), 99, 99]
