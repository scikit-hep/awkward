# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._errors import ErrorContext

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("length", [32, 4096])
def test_immediate_regularize_error_uses_metadata_note(monkeypatch, length):
    source = ak.to_backend(
        ak.Array(
            ak.contents.RegularArray(
                ak.contents.NumpyArray(np.arange(length * 8, dtype=np.int64)), 8
            )
        ),
        "cuda",
    )
    columns = ak.to_backend(ak.Array([0, 8]), "cuda")

    def forbidden(*args, **kwargs):
        raise AssertionError("Immediate CUDA errors must not format array values")

    monkeypatch.setattr(ErrorContext, "format_argument", forbidden)
    with pytest.raises((IndexError, ValueError), match="index out of range") as caught:
        source[:, columns]
    assert any("layout=" in note for note in caught.value.__notes__)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("length", [32, 4096])
def test_invalid_field_projection_uses_metadata_note(monkeypatch, option, length):
    inner_type = ak.contents.IndexedOptionArray if option else ak.contents.IndexedArray
    inner = inner_type(
        ak.index.Index64(np.array([1, 0], dtype=np.int64)),
        ak.contents.NumpyArray(np.array([10, 20])),
    )
    indices = np.zeros(length, dtype=np.int64)
    indices[length // 2] = 2
    array = ak.to_backend(
        ak.Array(
            ak.contents.IndexedArray(
                ak.index.Index64(indices), ak.contents.RecordArray([inner], ["x"])
            )
        ),
        "cuda",
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid CUDA projection must not format device values")

    monkeypatch.setattr(ErrorContext, "format_argument", forbidden)
    with pytest.raises(ValueError, match="index out of range") as caught:
        array["x"].to_list()
    assert any("<Array layout=" in note for note in caught.value.__notes__)
