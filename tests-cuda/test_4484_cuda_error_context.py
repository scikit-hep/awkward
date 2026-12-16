# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
import awkward._connect.cuda as cuda
from awkward._errors import ErrorContext
from awkward._nplikes.virtual import VirtualNDArray

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("length", [32, 4096])
@pytest.mark.parametrize("boundary", ["drain", "consume"])
def test_invalid_field_projection_uses_metadata_note(
    monkeypatch, option, length, boundary
):
    inner_type = ak.contents.IndexedOptionArray if option else ak.contents.IndexedArray
    inner = inner_type(
        ak.index.Index64(np.array([1, 0], dtype=np.int64)),
        ak.contents.NumpyArray(np.array([10, 20])),
    )
    indices = np.zeros(length, dtype=np.int64)
    indices[length // 2] = 2

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid CUDA projection must not format device values")

    with cp.cuda.Stream(non_blocking=True) as stream:
        array = ak.to_backend(
            ak.Array(
                ak.contents.IndexedArray(
                    ak.index.Index64(indices), ak.contents.RecordArray([inner], ["x"])
                )
            ),
            "cuda",
        )
        monkeypatch.setattr(ErrorContext, "format_argument", forbidden)
        result = array["x"]
        assert isinstance(result.layout.index.data, VirtualNDArray)
        assert len(result) == length  # Metadata remains available without consumption.
        with pytest.raises(ValueError, match="index out of range") as caught:
            if boundary == "drain":
                cuda.synchronize_cuda(stream)
            else:
                ak.to_backend(result, "cpu")
        assert (caught.value.id, caught.value.attempt) == (length // 2, 2)
        assert any("layout=IndexedArray" in note for note in caught.value.__notes__)
        # Draining or catching the first error must not make partial output readable.
        for _ in range(2):
            with pytest.raises(ValueError, match="index out of range") as repeated:
                ak.to_backend(result, "cpu")
            assert (repeated.value.id, repeated.value.attempt) == (length // 2, 2)
            assert len(repeated.value.__notes__) == 2
            assert "layout=IndexedArray" in repeated.value.__notes__[0]
            assert "ak.to_backend" in repeated.value.__notes__[1]
        cuda.synchronize_cuda(stream)
