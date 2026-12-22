# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.shape import unknown_length

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


def project(option=False, invalid=False):
    cls = ak.contents.IndexedOptionArray if option else ak.contents.IndexedArray
    inner = cls(
        ak.index.Index64(cp.asarray([2, -1, 0] if option else [2, 0, 1])),
        ak.contents.NumpyArray(cp.asarray([10, 20, 30])),
    )
    source = ak.Array(
        ak.contents.IndexedArray(
            ak.index.Index64(cp.asarray([0, 99 if invalid else 1, 2])),
            ak.contents.RecordArray([inner], ["x"]),
        )
    )
    return source["x"]


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("boundary", ["repr", "numba", "to_list_then_numba"])
def test_fresh_guard_is_concrete_for_display_and_numba(option, boundary):
    with cp.cuda.Stream(non_blocking=True) as stream:
        array = project(option)
        assert array.layout.is_all_materialized
        assert isinstance(array.layout.index._data, cp.ndarray)
        assert not array.layout.index._validation._resolved
        if boundary == "repr":
            assert "??" not in repr(array)
            assert "30" in repr(array)
        else:
            from numba import cuda

            ak.numba.register_and_check()

            @cuda.jit(extensions=[ak.numba.cuda])
            def first(array, output):
                if cuda.grid(1) == 0:
                    value = array[0]
                    output[0] = -1 if value is None else value

            if boundary == "to_list_then_numba":
                assert ak.to_list(array) == ([30, None, 10] if option else [30, 10, 20])
            output = cp.empty(1, dtype=cp.int64)
            first[128, 32, cuda.external_stream(stream.ptr)](array, output)
            stream.synchronize()
            np.testing.assert_array_equal(cp.asnumpy(output), [30])
        assert array.layout.index._validation._resolved
        assert isinstance(array.layout.index.data, cp.ndarray)
        assert ak.to_list(array) == ([30, None, 10] if option else [30, 10, 20])
        ak._connect.cuda.synchronize_cuda(stream)


@pytest.mark.parametrize("invalid", [False, True])
def test_typetracer_reads_no_validation_status(invalid):
    with cp.cuda.Stream(non_blocking=True) as stream:
        array = project(invalid=invalid)
        record = array.layout.index._validation
        traced = array.layout.to_typetracer(forget_length=True)
        assert traced.length is unknown_length
        assert not record._resolved
        if invalid:
            with pytest.raises(ValueError, match="index out of range"):
                ak._connect.cuda.synchronize_cuda(stream)
        else:
            ak._connect.cuda.synchronize_cuda(stream)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("export", ["cuda_interface", "dlpack", "ptr", "lookup"])
def test_invalid_concrete_guard_rejects_exports(option, export):
    from awkward._lookup import Lookup

    with cp.cuda.Stream(non_blocking=True) as stream:
        array = project(option, invalid=True)
        index = array.layout.index
        alias = index[1:]
        assert alias._validation is index._validation
        for _ in range(2):
            with pytest.raises(ValueError, match="index out of range") as caught:
                if export == "cuda_interface":
                    cp.asarray(alias)
                elif export == "dlpack":
                    alias.__dlpack__()
                elif export == "ptr":
                    _ = alias.ptr
                else:
                    Lookup(array.layout)
            assert (caught.value.id, caught.value.attempt) == (1, 99)
        ak._connect.cuda.synchronize_cuda(stream)


@pytest.mark.parametrize("producer,consumer", [(0, 1), (1, 0)])
@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("boundary", ["data", "to_cpu"])
def test_guard_drains_on_producer_device_and_restores_consumer(
    producer, consumer, invalid, boundary
):
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("requires two CUDA devices")
    with cp.cuda.Device(producer):
        with cp.cuda.Stream(non_blocking=True):
            array = project(invalid=invalid)
            index = array.layout.index
            assert not index._validation._resolved
    with cp.cuda.Device(consumer):
        with cp.cuda.Stream(non_blocking=True) as consumer_stream:
            for _ in range(2):
                if invalid:
                    with pytest.raises(
                        ValueError, match="index out of range"
                    ) as caught:
                        if boundary == "data":
                            _ = index.data
                        else:
                            ak.to_backend(array, "cpu")
                    assert (caught.value.id, caught.value.attempt) == (1, 99)
                elif boundary == "data":
                    assert index.data.device.id == producer
                else:
                    assert ak.to_backend(array, "cpu").to_list() == [30, 10, 20]
                assert cp.cuda.runtime.getDevice() == consumer
                assert cp.cuda.get_current_stream().ptr == consumer_stream.ptr
            assert index._validation._resolved
