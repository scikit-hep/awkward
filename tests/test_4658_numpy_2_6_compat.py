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
