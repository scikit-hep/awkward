# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "spread_contract", Path(__file__).with_name("test_4481_listarray_compute.py")
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
prepared_implementation = contract.prepared_implementation


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize(
    "length,width", [(0, 8), (32, 8), (65, 8), (4096, 8), (32, 4096)]
)
@pytest.mark.parametrize("overlap", [False, True])
def test_spread_runtime_metadata_and_pipeline(
    prepared_implementation, monkeypatch, dtype, length, width, overlap
):
    namespace, buffer, events = prepared_implementation
    offsets = np.arange(length + 1, dtype=dtype) * width
    if overlap and length > 2:
        offsets[-2] = 0
    output = np.full(length * width + 3, 123, dtype=np.int64).view(buffer)
    # Physical input has extra rows: the declared length must control access.
    advanced = np.arange(length + 5, dtype=np.int64).view(buffer)
    offsets = offsets.view(buffer)
    expected = output.copy()
    for row in range(length):
        expected[int(offsets[row]) : int(offsets[row + 1])] = advanced[row]
    setup = namespace["_Spread"]((output.dtype, advanced.dtype, offsets.dtype), length)
    setup.configure(length, 0, output.size)

    def no_upload(*args, **kwargs):
        raise AssertionError("spread must not upload runtime parameters")

    monkeypatch.setattr(namespace["cp"], "asarray", no_upload)
    events.clear()
    setup((output, advanced, offsets), object())
    np.testing.assert_array_equal(output, expected)
    assert setup.runtime_array is None
    assert all(state.data_ptr() == 0 for state in setup.states)
    if length > 64:
        assert [event[0] for event in events].count("transform") == 1
        assert [event[0] for event in events].count("reduce") == 1
        assert not any(
            event == ("allocate", setup.chunks, np.dtype(np.int64).str)
            for event in events
        )


def test_spread_order_reduction_arbitrary_trees(prepared_implementation):
    namespace, buffer, _ = prepared_implementation
    setup = namespace["_Spread"]((np.int64,) * 3, 4)
    arrays = (
        np.zeros(12, dtype=np.int64).view(buffer),
        np.arange(4, dtype=np.int64).view(buffer),
        np.array([0, 3, 1, 5, 9], dtype=np.int64).view(buffer),
        np.zeros(1, dtype=np.int64).view(buffer),
    )
    setup.bind(arrays)
    try:
        op = setup.reduce_operation
        for a, b, c in itertools.product((-2, -1, 0, 1, 2, 3), repeat=3):
            assert op(op(a, b), c) == op(a, op(b, c))
        assert op(-1, 1) == -2
        assert op(-1, 0) == -1
    finally:
        setup.clear()
