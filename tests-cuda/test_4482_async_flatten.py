# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


def test_flatten_error_is_deferred_and_stream_recovers():
    from awkward._connect.cuda import synchronize_cuda

    backend = ak.to_backend(ak.Array([1]), "cuda").layout.backend
    kernel = backend["awkward_IndexedArray_flatten_nextcarry", np.int64, np.int64]
    output = cp.full(3, -99, dtype=cp.int64)
    kernel(output, cp.asarray([0, -1, 4], dtype=cp.int64), 3, 2)
    with pytest.raises(ValueError, match="index out of range"):
        synchronize_cuda()
    kernel(output, cp.asarray([0, -1, 1], dtype=cp.int64), 3, 2)
    synchronize_cuda()
    assert output.get().tolist() == [0, 1, -99]
