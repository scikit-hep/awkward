# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

# NumPy 2.6 gave NumPy scalars `__dlpack__`: they must still be treated as
# scalars, not as 0-d arrays (or, for datetimes, fail DLPack export)


@pytest.mark.parametrize(
    "scalar",
    [
        np.float32(1.5),
        np.int8(-3),
        np.uint64(7),
        np.bool_(True),
        np.complex64(1 + 2j),
        np.datetime64("2020-01-02", "D"),
        np.timedelta64(5, "ms"),
    ],
)
def test_to_layout_numpy_scalar(scalar):
    assert ak.to_layout(scalar, primitive_policy="pass-through") is scalar

    layout = ak.to_layout(scalar, primitive_policy="promote")
    assert isinstance(layout, ak.contents.NumpyArray)
    assert layout.dtype == scalar.dtype
    assert layout.to_list() == [scalar.item()]


def test_fill_none_numpy_scalar():
    array = ak.Array([1.5, None, 3.5, None])
    result = ak.fill_none(ak.values_astype(array, np.float32), np.float32(0))
    assert str(result.type) == "4 * float32"
    assert result.to_list() == [1.5, 0, 3.5, 0]

    result = ak.fill_none(ak.Array([[1], None]), np.int64(0), axis=None)
    assert result.to_list() == [[1], 0]


def test_full_like_datetime64_scalar():
    array = ak.Array([{"x": 1}, {"x": 2}])
    result = ak.full_like(array, np.datetime64(20, "s"), dtype="M8[s]")
    assert result.x.to_list() == [np.datetime64(20, "s")] * 2
    assert str(result.type) == "2 * {x: datetime64[s]}"


def test_linear_fit_numpy_scalar_weight():
    fit = ak.linear_fit(
        ak.Array([[1.0, 2.0, 3.0]]), ak.Array([[2.0, 4.0, 6.0]]), axis=-1
    )
    assert fit.slope.to_list() == pytest.approx([2.0])
    assert fit.intercept.to_list() == pytest.approx([0.0], abs=1e-12)


# Arrow has no unit multipliers: `to_arrow` converts to the base unit
# instead of reinterpreting the values in it


@pytest.mark.parametrize(
    ("dtype", "base"),
    [
        ("M8[2us]", "M8[us]"),
        ("M8[5ns]", "M8[ns]"),
        ("M8[3ms]", "M8[ms]"),
        ("M8[10s]", "M8[s]"),
        ("M8[2D]", "M8[D]"),
        ("m8[2us]", "m8[us]"),
        ("m8[3ms]", "m8[ms]"),
        ("m8[10s]", "m8[s]"),
    ],
)
@pytest.mark.parametrize("extensionarray", [True, False])
def test_to_arrow_unit_multiplier(dtype, base, extensionarray):
    pytest.importorskip("pyarrow")

    # NaT in day units does not survive the date32 conversion, which is a
    # separate issue from the multiplier
    nat = [] if base == "M8[D]" else ["NaT"]
    values = np.array([1, 2, 300, *nat], dtype=dtype)
    expected = values.astype(base)

    array = ak.Array(values)
    returned = ak.from_arrow(ak.to_arrow(array, extensionarray=extensionarray))
    assert returned.layout.dtype == np.dtype(base)
    assert returned.to_list() == expected.tolist()

    nested = ak.Array([values[:2], [], values[2:]])
    returned = ak.from_arrow(ak.to_arrow(nested, extensionarray=extensionarray))
    assert returned.to_list() == [expected[:2].tolist(), [], expected[2:].tolist()]

    mask = [i != 1 for i in range(len(values))]
    optional = ak.mask(array, mask)
    returned = ak.from_arrow(ak.to_arrow(optional, extensionarray=extensionarray))
    assert returned.to_list() == [
        x if valid else None for x, valid in zip(expected.tolist(), mask, strict=True)
    ]


def test_to_arrow_unit_multiplier_storage():
    pytest.importorskip("pyarrow")

    array = ak.Array(np.array([1, 2], dtype="M8[2us]"))
    storage = ak.to_arrow(array, extensionarray=False)
    assert str(storage.type) == "timestamp[us]"
    assert storage.cast("int64").to_pylist() == [2, 4]
