# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
import awkward._connect.cuda as cuda

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("values", [[5], [0, 0, 0], [2, 4, 6], [0, 2, 5], [4, 2, 3]])
def test_regular_shape_and_errors_without_offset_scalar_reads(
    dtype, values, monkeypatch
):
    cpu = ak.contents.ListOffsetArray(
        ak.index.Index(np.asarray(values, dtype=dtype)),
        ak.contents.NumpyArray(np.arange(10)),
        parameters={"custom": "preserved"},
    )
    try:
        expected = cpu.to_RegularArray()
        message = None
    except ValueError as error:
        expected = None
        message = str(error).split(" (in compiled code:")[0]
    with cp.cuda.Stream(non_blocking=True) as stream:
        gpu = ak.to_backend(cpu, "cuda", highlevel=False)
        original = ak.index.Index.__getitem__

        def no_scalar(self, where):
            if self is gpu.offsets:
                raise AssertionError("to_regular read an offset scalar separately")
            return original(self, where)

        monkeypatch.setattr(ak.index.Index, "__getitem__", no_scalar)
        if message is not None:
            with pytest.raises(ValueError, match=r"monotonically|cannot convert"):
                gpu.to_RegularArray()
        else:
            actual = gpu.to_RegularArray()
            assert actual.size == expected.size
            assert actual.length == expected.length
            assert actual.parameters == expected.parameters
            assert ak.to_list(actual) == ak.to_list(expected)
        cuda.synchronize_cuda(stream)


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("external_drain", [False, True])
@pytest.mark.parametrize("width", [2, 2048])
def test_drop_offsets_are_guarded_and_survive_external_drain(
    invalid, external_drain, width
):
    values = np.asarray([0, width, 2 * width], dtype=np.int64)
    indexes = np.where(np.arange(2 * width) % 2 == 0, -1, 0).astype(np.int64)
    if invalid:
        values[-1] += 1
    with cp.cuda.Stream(non_blocking=True) as stream:
        source = ak.contents.ListOffsetArray(
            ak.index.Index64(cp.asarray(values)),
            ak.contents.NumpyArray(cp.arange(2 * width)),
        )
        result = source._rebuild_without_nones(
            ak.index.Index64(cp.asarray(indexes)),
            ak.contents.NumpyArray(cp.arange(width)),
        )
        assert result.offsets.is_all_materialized
        assert result.length == 2
        if external_drain:
            if invalid:
                with pytest.raises(ValueError, match=r"offsets\[i\] > len\(content\)"):
                    cuda.synchronize_cuda(stream)
            else:
                cuda.synchronize_cuda(stream)
        for _ in range(2):
            if invalid:
                with pytest.raises(ValueError, match="offsets") as caught:
                    ak.to_backend(result, "cpu")
                assert caught.value.id == 2
                assert caught.value.attempt == ak._util.kSliceNone
            else:
                assert cp.asnumpy(cp.asarray(result.offsets.data)).tolist() == [
                    0,
                    width // 2,
                    width,
                ]
        cuda.synchronize_cuda(stream)


def test_drop_none_public_matches_cpu():
    source = ak.Array([[1, None, 2], [], [None, 3]])
    expected = ak.drop_none(source, axis=1)
    with cp.cuda.Stream(non_blocking=True) as stream:
        gpu = ak.to_backend(source, "cuda")
        result = ak.drop_none(gpu, axis=1)
        assert result.type == expected.type
        assert ak.to_list(result) == ak.to_list(expected)
        cuda.synchronize_cuda(stream)


@pytest.mark.parametrize("invalid", [False, True])
def test_drop_offsets_validate_on_producer_and_restore_consumer(invalid):
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("requires two CUDA devices")
    with cp.cuda.Device(0):
        with cp.cuda.Stream(non_blocking=True):
            source = ak.contents.ListOffsetArray(
                ak.index.Index64(cp.asarray([0, 2, 5 if invalid else 4])),
                ak.contents.NumpyArray(cp.arange(4)),
            )
            result = source._rebuild_without_nones(
                ak.index.Index64(cp.asarray([-1, 0, -1, 0])),
                ak.contents.NumpyArray(cp.arange(2)),
            )
            assert not result.offsets._validation._resolved
    with cp.cuda.Device(1):
        with cp.cuda.Stream(non_blocking=True) as consumer:
            for _ in range(2):
                if invalid:
                    with pytest.raises(ValueError, match="offsets"):
                        ak.to_backend(result, "cpu")
                else:
                    assert ak.to_backend(
                        result, "cpu", highlevel=False
                    ).offsets.data.tolist() == [
                        0,
                        1,
                        2,
                    ]
                assert cp.cuda.runtime.getDevice() == 1
                assert cp.cuda.get_current_stream().ptr == consumer.ptr


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("preceding_status_free", [False, True, "legacy"])
def test_blocking_status_copy_replaces_explicit_producer_fence(
    invalid, preceding_status_free
):
    # Exercise a real blocking CuPy copy while rejecting a separate explicit
    # fence. The status copy must cover work queued after the status write too.
    with cp.cuda.Stream(non_blocking=True) as producer:
        cuda.synchronize_cuda(producer)
        error_word = cp.array(cuda.NO_ERROR)
        status_data = cp.asarray([int(invalid)], dtype=cp.int64)
        output = cp.empty(4096, dtype=cp.int64)
        output.fill(123)
        reads = []

        class Stream:
            ptr = producer.ptr

            def synchronize(self):
                raise AssertionError("redundant explicit producer fence")

            def __enter__(self):
                return producer.__enter__()

            def __exit__(self, *args):
                return producer.__exit__(*args)

        stream = Stream()

        class Status:
            def __init__(self, data):
                self.data = data
                self.device = data.device

            def get(self, *, stream=None):
                assert stream.ptr == producer.ptr
                reads.append("legacy" if self.data is error_word else "deferred")
                # CuPy requires its concrete Stream, not the fence-counting
                # adapter. Forward both the legacy and deferred status reads.
                return self.data.get(stream=producer)

        invocation = cuda.Invocation("blocking_status_fence", None, legacy=False)
        token = cuda._active_invocation.set(
            (invocation, producer.ptr, cp.cuda.runtime.getDevice())
        )
        try:
            record = cuda.defer_status(
                Status(status_data),
                lambda value: ValueError("invalid offsets") if value[0] else None,
                stream=stream,
                keepalive=(output,),
            )
        finally:
            cuda._active_invocation.reset(token)
        preceding = cuda.Invocation(
            "carry", None, legacy=preceding_status_free == "legacy"
        )
        contexts = [preceding, invocation] if preceding_status_free else [invocation]
        cuda.cuda_streamptr_to_contexts[producer.ptr] = (Status(error_word), contexts)
        for _ in range(2):
            if invalid:
                with pytest.raises(ValueError, match="invalid offsets"):
                    record.check()
            else:
                record.check()
        expected_reads = (["legacy"] if preceding_status_free == "legacy" else []) + [
            "deferred"
        ]
        assert reads == expected_reads
        assert record._resolved
        assert invocation.deferred_statuses == []
        np.testing.assert_array_equal(output.get(), np.full(4096, 123))
