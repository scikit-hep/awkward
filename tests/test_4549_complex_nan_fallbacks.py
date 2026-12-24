# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._complex_nan import try_reduce_dense
from awkward._nplikes.numpy import Numpy
from awkward._nplikes.virtual import VirtualNDArray


def fallback_input(kind):
    data = np.array([1 + 2j, complex(3, np.nan), 5 + 2j, 7 - 1j])
    if kind == "python-list":
        return [[1 + 2j, complex(3, np.nan)], [5 + 2j, 7 - 1j]]
    if kind == "real":
        return np.array([[1.0, np.nan], [2.0, 3.0]])
    if kind == "nested":
        return ak.Array([[[1 + 2j, complex(3, np.nan)], [5 + 2j]], [[], []]])
    if kind == "content-parameters":
        return ak.Array(
            ak.contents.RegularArray(
                ak.contents.NumpyArray(data, parameters={"unit": "sensor"}), 2
            )
        )
    if kind == "strided-content":
        backing = np.repeat(data, 2)
        return ak.Array(
            ak.contents.RegularArray(ak.contents.NumpyArray(backing[::2]), 2)
        )
    if kind == "strided-matrix":
        backing = np.repeat(data.reshape(2, 2), 2, axis=1)
        return ak.Array(ak.contents.NumpyArray(backing[:, ::2]))
    if kind == "empty-offsets":
        return ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(np.array([0], dtype=np.int64)),
                ak.contents.NumpyArray(np.empty(0, dtype=np.complex128)),
            )
        )
    if kind == "empty-matrix":
        return ak.Array(np.empty((2, 0), dtype=np.complex128))
    if kind == "named-axes":
        return ak.with_named_axis(ak.Array(data.reshape(2, 2)), ("events", "items"))
    raise AssertionError(kind)


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "kind",
    [
        "python-list",
        "real",
        "nested",
        "content-parameters",
        "strided-content",
        "strided-matrix",
        "empty-offsets",
        "empty-matrix",
        "named-axes",
    ],
)
@pytest.mark.parametrize("operation", [ak.nansum, ak.nanmean])
@pytest.mark.parametrize("mask_identity", [False, True])
@pytest.mark.parametrize("keepdims", [False, True])
def test_ineligible_layouts_use_masked_reduction(
    monkeypatch, kind, operation, mask_identity, keepdims
):
    from awkward._backends.numpy import NumpyBackend

    array = fallback_input(kind)
    options = {"axis": -1, "mask_identity": mask_identity, "keepdims": keepdims}
    ordinary = ak.sum if operation is ak.nansum else ak.mean
    expected = ordinary(ak.nan_to_none(array), **options)

    original = NumpyBackend.__getitem__

    def forbid_fused_kernel(self, key):
        assert key[0] != "awkward_reduce_nansum_count_complex", (
            "ineligible layout entered the fused sum path"
        )
        return original(self, key)

    monkeypatch.setattr(NumpyBackend, "__getitem__", forbid_fused_kernel)
    actual = operation(array, **options)
    assert actual.layout.form == expected.layout.form
    assert actual.attrs == expected.attrs
    actual_np, expected_np = ak.to_numpy(actual), ak.to_numpy(expected)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(actual_np), np.ma.getmaskarray(expected_np)
    )
    np.testing.assert_array_equal(
        np.ma.compressed(actual_np), np.ma.compressed(expected_np)
    )


def test_virtual_content_rejected_without_materialization():
    calls = []

    def generate():
        calls.append("materialized")
        return np.array([1 + 2j, complex(3, np.nan), 5 + 2j, 7 - 1j])

    buffer = VirtualNDArray(Numpy.instance(), (4,), np.complex128, generate)
    array = ak.Array(ak.contents.RegularArray(ak.contents.NumpyArray(buffer), 2))
    assert (
        try_reduce_dense(array, -1, False, False, True, None, None, mean=False) is None
    )
    assert calls == []
    np.testing.assert_array_equal(
        ak.to_numpy(ak.nansum(array, axis=-1)), [1 + 2j, 12 + 1j]
    )
    assert calls == ["materialized"]
