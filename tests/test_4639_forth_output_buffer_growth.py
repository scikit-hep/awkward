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


@pytest.mark.parametrize("initial", [0, 1, 3])
@pytest.mark.parametrize("resize", [1.0, 1.5, 8.0])
def test_write_one_grows(initial, resize):
    vm = ak.forth.ForthMachine64(
        "output out int64 10000 0 do i out <- stack loop",
        output_initial_size=initial,
        output_resize_factor=resize,
    )
    vm.run({})
    assert vm.output("out").tolist() == list(range(10000))


@pytest.mark.parametrize("dtype", ["int8", "int32", "float64", "uint64"])
def test_bulk_read_grows(dtype):
    data = np.arange(5000, dtype=np.int32)
    vm = ak.forth.ForthMachine64(
        f"input data output out {dtype} 5 0 do 1000 data #i-> out loop",
        output_initial_size=1,
    )
    vm.run({"data": data})
    out = vm.output("out")
    assert out.dtype == np.dtype(dtype)
    assert out.tolist() == data.astype(dtype).tolist()


def test_dup_add_and_rewind_across_growth():
    vm = ak.forth.ForthMachine64(
        """
        output a int32 output b int64
        7 a <- stack 500 a dup
        0 b <- stack 500 0 do 1 b +<- stack loop
        100 b rewind
        """,
        output_initial_size=1,
    )
    vm.run({})
    assert vm.output("a").tolist() == [7] * 501
    assert vm.output("b").tolist() == list(range(401))


def test_output_taken_mid_run_is_not_invalidated():
    # A NumPy array returned by output() shares the buffer; growing the buffer
    # afterwards must not move or free that memory.
    vm = ak.forth.ForthMachine64(
        "output out int64 3 0 do i out <- stack loop pause "
        "100000 3 do i out <- stack loop",
        output_initial_size=1,
    )
    vm.begin({})
    vm.resume()
    first = vm.output("out")
    assert first.tolist() == [0, 1, 2]
    vm.resume()
    assert first.tolist() == [0, 1, 2]
    assert vm.output("out").tolist() == list(range(100000))


def test_output_survives_machine():
    vm = ak.forth.ForthMachine64(
        "output out float64 1000 0 do i out <- stack loop",
        output_initial_size=1,
    )
    vm.run({})
    out = vm.output("out")
    del vm
    assert out.tolist() == [float(i) for i in range(1000)]
