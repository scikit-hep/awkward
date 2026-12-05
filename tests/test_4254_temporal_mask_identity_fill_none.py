# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak


def _make_temporal_list(offsets, values, dtype):
    flat = np.array(values, dtype=dtype)
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.array(offsets, dtype=np.int64)),
            ak.contents.NumpyArray(flat),
        )
    )


@pytest.mark.parametrize("unit", ["s", "ms", "ns"])
def test_mean_temporal_mask_identity_false_preserves_dtype(unit):
    dtype = f"timedelta64[{unit}]"
    arr = _make_temporal_list([0, 3, 5], [1, 2, 3, 4, 5], dtype)

    res = ak.mean(arr, axis=1)
    assert str(res.type) == f"2 * {dtype}"
    assert np.array_equal(ak.to_numpy(res), np.array([2, 4], dtype=dtype))

    arr_with_empty = _make_temporal_list([0, 3, 3, 5], [1, 2, 3, 4, 5], dtype)
    res_empty = ak.mean(arr_with_empty, axis=1)
    assert str(res_empty.type) == f"3 * {dtype}"
    out = ak.to_numpy(res_empty)
    assert out[0] == np.timedelta64(2, unit)
    assert np.isnat(out[1])
    assert out[2] == np.timedelta64(4, unit)

    # mask_identity=True remains an option temporal array
    res_masked = ak.mean(arr_with_empty, axis=1, mask_identity=True)
    assert str(res_masked.type) == f"3 * ?{dtype}"


@pytest.mark.parametrize(
    "dtype", ["timedelta64[s]", "datetime64[s]", "timedelta64[ms]"]
)
def test_ptp_temporal_mask_identity_false_preserves_dtype(dtype):
    unit = dtype.split("[")[1][:-1]
    arr = _make_temporal_list([0, 3, 3, 5], [1, 2, 3, 4, 5], dtype)

    res = ak.ptp(arr, axis=1, mask_identity=False)
    assert str(res.type) == f"3 * timedelta64[{unit}]"
    out = ak.to_numpy(res)
    assert out[0] == np.timedelta64(2, unit)
    assert np.isnat(out[1])
    assert out[2] == np.timedelta64(1, unit)


def test_fill_none_with_missing_value_mixed_record():
    from awkward._layout import fill_none_with_missing_value

    dt = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, -1, 1], dtype=np.int64)),
            ak.contents.NumpyArray(np.array([10, 30], dtype="timedelta64[s]")),
        )
    )
    num = ak.Array([1.0, None, 5.0])
    rec = ak.zip({"dt": dt, "num": num})

    res = fill_none_with_missing_value(rec, np.nan, axis=-1)
    assert str(res.type) == "3 * {dt: timedelta64[s], num: float64}"
    dt_np = ak.to_numpy(res["dt"])
    num_np = ak.to_numpy(res["num"])
    assert dt_np[0] == np.timedelta64(10, "s")
    assert np.isnat(dt_np[1])
    assert dt_np[2] == np.timedelta64(30, "s")
    assert num_np[0] == 1.0
    assert np.isnan(num_np[1])
    assert num_np[2] == 5.0


def test_mean_temporal_axis_none_empty():
    empty = ak.Array(np.array([], dtype="timedelta64[s]"))
    res = ak.mean(empty, axis=None)
    assert isinstance(res, np.timedelta64)
    assert np.isnat(res)
    assert res.dtype == np.dtype("timedelta64[s]")


def test_mean_temporal_typetracer():
    arr = _make_temporal_list([0, 3, 3, 5], [1, 2, 3, 4, 5], "timedelta64[s]")
    tt = ak.Array(arr.layout.to_typetracer())
    res = ak.mean(tt, axis=1)
    assert str(res.type) == "3 * timedelta64[s]"
