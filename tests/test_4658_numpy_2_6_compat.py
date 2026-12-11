# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

# NumPy scalars have `__dlpack__` (NumPy >= 2.6), but must still be treated
# as scalars, not as 0-d arrays (or, for datetimes, fail DLPack export)


class DLPackScalar(np.float32):
    """Has `__dlpack__` like NumPy >= 2.6 scalars, on any NumPy version."""

    def __dlpack__(self, *args, **kwargs):
        raise BufferError("DLPack export of a NumPy scalar")

    def __dlpack_device__(self):
        return (1, 0)


@pytest.mark.parametrize(
    "scalar",
    [
        DLPackScalar(2.5),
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


# Arrow has no unit multipliers: `to_arrow` converts to the base unit
# instead of reinterpreting the values in it


@pytest.mark.parametrize("dtype", ["M8[2us]", "M8[5ns]", "M8[2D]", "m8[3ms]"])
@pytest.mark.parametrize("extensionarray", [True, False])
def test_to_arrow_unit_multiplier(dtype, extensionarray):
    pytest.importorskip("pyarrow")

    unit, _ = np.datetime_data(dtype)
    base = np.dtype(f"{dtype[0]}8[{unit}]")
    # NaT does not survive the date32 conversion of day units, which is a
    # separate issue from the multiplier
    values = np.array([1, 2, 300] + ([] if unit == "D" else ["NaT"]), dtype=dtype)
    expected = values.astype(base).tolist()
    expected[1] = None

    array = ak.unflatten(
        ak.mask(values, [i != 1 for i in range(len(values))]), [2, 0, len(values) - 2]
    )
    returned = ak.from_arrow(ak.to_arrow(array, extensionarray=extensionarray))
    assert returned.to_list() == [expected[:2], [], expected[2:]]
    assert str(returned.type).endswith(f"?{base}")


@pytest.mark.parametrize("value", [2**62, -(2**62)])
def test_to_arrow_unit_multiplier_overflow(value):
    pytest.importorskip("pyarrow")

    # does not fit in int64 in the base unit; raise rather than export wrong values
    array = ak.Array(np.array([value, "NaT"], dtype="M8[1000ns]"))
    with pytest.raises(OverflowError, match="do not fit in int64"):
        ak.to_arrow(array)

    # the largest values that fit, and NaT, are kept
    limit = np.iinfo(np.int64).max // 1000
    array = ak.Array(np.array([limit, -limit, "NaT"], dtype="M8[1000ns]"))
    returned = ak.from_arrow(ak.to_arrow(array))
    assert returned.to_numpy().view(np.int64).tolist() == [
        limit * 1000,
        -limit * 1000,
        np.iinfo(np.int64).min,
    ]
