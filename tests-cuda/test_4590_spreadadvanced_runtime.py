# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("overlap", [False, True])
def test_spread_metadata_reuse_without_upload(dtype, overlap, monkeypatch):
    from awkward._connect.cuda import _listarray_prepared as prepared
    from awkward._connect.cuda._listarray import _Stream

    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        # Warm every distinct small/check/reduce/write operator before forbidding
        # construction; the final calls vary logical length and buffer pointers.
        prepared._setup.cache_clear()
        cases = []
        for length, width in ((32, 8), (4096, 8), (32, 4096), (65, 3), (33, 7)):
            offsets = np.arange(length + 1, dtype=dtype) * width
            if overlap:
                offsets[-2] = 0
            source = np.arange(length + 5, dtype=np.int64)
            expected = np.full(length * width + 3, 123, dtype=np.int64)
            for row in range(length):
                expected[int(offsets[row]) : int(offsets[row + 1])] = source[row]
            arrays = (
                cp.full(expected.size, 123, dtype=cp.int64),
                cp.asarray(source),
                cp.asarray(offsets),
            )
            cases.append((length, arrays, expected))
            prepared.run("spread", arrays, length, 0, _Stream())
        stream.synchronize()
        info = prepared._setup.cache_info()
        assert info.misses == 1

        def forbidden(*args, **kwargs):
            raise AssertionError("warmed spread must not upload parameters or build")

        monkeypatch.setattr(prepared.cp, "asarray", forbidden)
        monkeypatch.setattr(prepared, "make_unary_transform", forbidden)
        monkeypatch.setattr(prepared, "make_reduce_into", forbidden)
        monkeypatch.setattr(prepared, "make_op_adapter", forbidden)
        for length, arrays, expected in reversed(cases):
            arrays[0].fill(123)
            prepared.run("spread", arrays, length, 0, _Stream())
            stream.synchronize()
            np.testing.assert_array_equal(arrays[0].get(), expected)
        assert prepared._setup.cache_info().misses == 1
