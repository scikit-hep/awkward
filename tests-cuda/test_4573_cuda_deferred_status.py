# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward._connect.cuda as cuda
from awkward._kernels import CudaComputeKernel

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("fail", [False, True])
def test_nondefault_stream_status(fail):
    stream = cp.cuda.Stream(non_blocking=True)

    def decode(value):
        row, attempt = value
        return (
            None if row == -1 else ValueError(f"first row {row}, attempted {attempt}")
        )

    def impl():
        status = cp.empty(2, dtype=cp.int64)
        status[0] = 7 if fail else -1
        status[1] = 123
        cuda.defer_status(status, decode, stream=stream)

    with stream:
        CudaComputeKernel(impl, ("deferred_test",))()
        assert len(cuda.cuda_streamptr_to_contexts[stream.ptr][1]) == 1
        if fail:
            with pytest.raises(ValueError, match="first row 7, attempted 123"):
                cuda.synchronize_cuda(stream)
        else:
            cuda.synchronize_cuda(stream)
        assert cuda.cuda_streamptr_to_contexts[stream.ptr][1] == []


def test_failed_launch_status_is_not_decoded():
    stream = cp.cuda.Stream(non_blocking=True)
    decoded = []
    original = RuntimeError("submission failed")

    def decoder(value):
        decoded.append(value)
        raise AssertionError("aborted status must not be decoded")

    def impl():
        status = cp.empty(2, dtype=cp.int64)
        scratch = cp.arange(1024, dtype=cp.int64)
        cuda.defer_status(status, decoder, stream=stream, keepalive=(scratch,))
        scratch *= 2
        raise original

    with stream:
        with pytest.raises(RuntimeError, match="submission failed") as caught:
            CudaComputeKernel(impl, ("deferred_test",))()
        assert caught.value is original
        assert cuda._active_invocation.get() is None
        assert len(cuda.cuda_streamptr_to_contexts[stream.ptr][1]) == 1
        cuda.synchronize_cuda(stream)
        assert not decoded
        assert cuda.cuda_streamptr_to_contexts[stream.ptr][1] == []
