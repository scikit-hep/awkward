# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from awkward._connect.cuda._segment_hint import regular_segment_size, segmented_reduce
from awkward._nplikes.cupy import Cupy
from tests.test_4482_cuda_reduction_synchronization import DeviceOffsets


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("count", [0, 1, 4096, 4097])
@pytest.mark.parametrize("input_kind", ["array", "empty", "matrix", "iterator"])
def test_small_dispatch_boundary(monkeypatch, count, input_kind):
    monkeypatch.setattr(Cupy, "instance", lambda: SimpleNamespace(_module=np))
    inputs = {
        "array": np.arange(8194),
        "empty": np.empty(0),
        "matrix": np.empty((2, 2)),
        "iterator": object(),
    }
    offsets = DeviceOffsets(np.arange(count + 1) * 2)
    start, stop = offsets[:-1], offsets[1:]
    result = segmented_reduce(
        lambda **kw: kw["max_segment_size"],
        d_in=inputs[input_kind],
        num_segments=count,
        start_offsets_in=start,
        end_offsets_in=stop,
    )
    assert result == (2 if count > 4096 else 8194 if input_kind == "array" else None)
    assert start.reads == stop.reads == (1 if count > 4096 else 0)


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("explicit", [None, 0, 7])
@pytest.mark.parametrize("known", [False, True])
def test_small_dispatch_hint_precedence(monkeypatch, explicit, known):
    monkeypatch.setattr(Cupy, "instance", lambda: SimpleNamespace(_module=np))
    offsets = DeviceOffsets([0, 2, 4])
    start, stop = offsets[:-1], offsets[1:]
    with regular_segment_size(offsets, 2, 2) if known else nullcontext():
        result = segmented_reduce(
            lambda **kw: kw["max_segment_size"],
            d_in=np.arange(4),
            num_segments=2,
            start_offsets_in=start,
            end_offsets_in=stop,
            max_segment_size=explicit,
        )
    assert result == (explicit if explicit is not None else 2 if known else 4)
    assert start.reads == stop.reads == 0
