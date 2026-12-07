# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import sys

import numpy as np
import pytest

import awkward as ak

pytestmark = pytest.mark.skipif(
    sys.byteorder == "big",
    reason="AwkwardForth not yet supported on big-endian systems",
)

# (Forth read code, NumPy dtype, output dtype, values)
CASES = [
    ("h", "i2", "int16", [1, -2, 300, -32768, 32767]),
    ("H", "u2", "uint16", [1, 2, 300, 65535]),
    ("i", "i4", "int32", [1, -2, 70000, -(2**31), 2**31 - 1]),
    ("I", "u4", "uint32", [1, 70000, 2**32 - 1]),
    ("q", "i8", "int64", [1, -2, 2**40, -(2**63), 2**63 - 1]),
    ("Q", "u8", "uint64", [1, 2**40, 2**64 - 1]),
    ("f", "f4", "float32", [1.5, -2.25, 3.0e30]),
    ("d", "f8", "float64", [1.5, -2.25, 3.0e300]),
    ("n", "i8" if np.dtype(np.intp).itemsize == 8 else "i4", "int64", [1, -2, 300]),
    ("N", "u8" if np.dtype(np.intp).itemsize == 8 else "u4", "uint64", [1, 2, 300]),
]


@pytest.mark.parametrize(("code", "npdtype", "outdtype", "values"), CASES)
@pytest.mark.parametrize("order", [">", "<"])
def test_bulk_read_to_output(code, npdtype, outdtype, values, order):
    bang = "!" if order == ">" else ""
    data = np.array(values, dtype=order + npdtype)
    original = data.copy()
    vm = ak.forth.ForthMachine64(
        f"input data output out {outdtype} {len(values)} data #{bang}{code}-> out"
    )
    vm.run({"data": data})
    assert vm.output("out").tolist() == pytest.approx(values)
    # big-endian bulk reads swap the input in place and must swap it back
    assert data.tobytes() == original.tobytes()


@pytest.mark.parametrize(("code", "npdtype", "outdtype", "values"), CASES)
@pytest.mark.parametrize("order", [">", "<"])
def test_single_reads_to_output(code, npdtype, outdtype, values, order):
    bang = "!" if order == ">" else ""
    data = np.array(values, dtype=order + npdtype)
    reads = " ".join([f"data {bang}{code}-> out"] * len(values))
    vm = ak.forth.ForthMachine64(f"input data output out {outdtype} {reads}")
    vm.run({"data": data})
    assert vm.output("out").tolist() == pytest.approx(values)


@pytest.mark.parametrize(
    ("code", "npdtype", "values"),
    [
        ("h", "i2", [1, -2, 300]),
        ("i", "i4", [1, -2, 70000]),
        ("q", "i8", [1, -2, 2**40]),
        ("n", "i8" if np.dtype(np.intp).itemsize == 8 else "i4", [1, -2, 300]),
        ("N", "u8" if np.dtype(np.intp).itemsize == 8 else "u4", [1, 2, 300]),
        # floats are truncated to integers on the int64 stack
        ("f", "f4", [1.0, -2.0, 300.0]),
        ("d", "f8", [1.0, -2.0, 2.0**40]),
    ],
)
def test_big_endian_read_to_stack(code, npdtype, values):
    data = np.array(values, dtype=">" + npdtype)
    vm = ak.forth.ForthMachine64(
        f"input data output out int64 {len(values)} data #!{code}-> stack "
        + "out <- stack " * len(values)
    )
    vm.run({"data": data})
    assert vm.output("out").tolist() == values[::-1]
