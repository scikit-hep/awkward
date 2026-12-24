# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize(
    ("reducer", "numpy_reducer"), [(ak.min, np.min), (ak.max, np.max)]
)
@pytest.mark.parametrize(
    "dtype", [np.bool_, np.complex64, np.complex128, np.clongdouble]
)
@pytest.mark.parametrize("initial", [None, 0, 1, 2, False, True])
@pytest.mark.parametrize("axis", [None, 0, 1, -1, -2])
@pytest.mark.parametrize("regular", [False, True])
@pytest.mark.parametrize("mask_identity", [False, True])
def test_bool_complex_initial(
    reducer, numpy_reducer, dtype, initial, axis, regular, mask_identity
):
    values = (
        [[True, True], [False, False]]
        if dtype == np.bool_
        else [[1 + 1j, 1 - 1j], [1 + 2j, 1 - 2j]]
    )
    data = np.array(values, dtype=dtype)
    array = ak.values_astype(ak.Array(data if regular else values), dtype)
    kwargs = {} if initial is None else {"initial": dtype(initial)}
    expected = numpy_reducer(data, axis=axis, **kwargs)
    actual = reducer(array, axis=axis, initial=initial, mask_identity=mask_identity)
    assert ak.to_list(actual) == expected.tolist()
    if axis is not None:
        assert ak.to_numpy(actual).dtype == data.dtype
        traced = reducer(
            ak.Array(array.layout.to_typetracer()),
            axis=axis,
            initial=initial,
            mask_identity=mask_identity,
        )
        assert traced.layout.form == actual.layout.form
        if initial is not None and axis in (1, -1):
            empty = reducer(
                array[:, :0], axis=axis, initial=initial, mask_identity=mask_identity
            )
            assert empty.to_list() == (
                [None, None] if mask_identity else [dtype(initial).item()] * 2
            )


def test_kernel_unsupported_cast_16_byte_clongdouble():
    # np.clongdouble is 16 bytes on Windows and macOS arm64 only, so stand in for
    # it: a 16-byte complex type that is not complex128
    from awkward.contents.numpyarray import _kernel_unsupported_cast

    class Sixteen:
        kind = "c"
        itemsize = 16
        type = np.clongdouble

    assert _kernel_unsupported_cast(Sixteen) == np.dtype(np.complex128)
    assert _kernel_unsupported_cast(np.dtype(np.complex128)) is None
    assert _kernel_unsupported_cast(np.dtype(np.complex64)) is None
