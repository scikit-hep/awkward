# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
def test_min_range_and_pad_none_on_nonblocking_stream(dtype, monkeypatch):
    from awkward._connect.cuda import _compute

    streams = []
    original = _compute.reduce_into.__wrapped__

    def record(*args, **kwargs):
        streams.append(kwargs["stream"].__cuda_stream__())
        return original(*args, **kwargs)

    monkeypatch.setattr(_compute, "reduce_into", _compute._on_current_stream(record))
    source = ak.Array(
        ak.contents.ListArray(
            ak.index.Index(np.array([0, 4, 2, 7], dtype=dtype)),
            ak.index.Index(np.array([3, 4, 5, 9], dtype=dtype)),
            ak.contents.NumpyArray(np.arange(10)),
        )
    )
    expected = ak.pad_none(source, 4).to_list()
    for _ in range(3):
        with cp.cuda.Stream(non_blocking=True) as stream:
            array = ak.to_backend(source, "cuda")
            # Exercise both direct int64 output and the narrower temporary path.
            result = cp.full(1, 999, dtype=cp.int64)
            _compute.awkward_ListArray_min_range(
                result, array.layout.starts.data, array.layout.stops.data, 4
            )
            assert result.get().tolist() == [0]
            assert streams[-1] == (0, stream.ptr)
            before = len(streams)
            assert ak.pad_none(array, 4).to_list() == expected
            assert len(streams) > before
            assert all(value == (0, stream.ptr) for value in streams[before:])
