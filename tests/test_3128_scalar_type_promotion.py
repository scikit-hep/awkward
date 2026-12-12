# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from enum import IntEnum, IntFlag

import numpy as np
import pytest

import awkward as ak


class ParticleOrigin(IntEnum):
    NonDefined = 0
    SingleElec = 1
    SingleMuon = 2
    OverflowInt8 = 512


class ParticleFlags(IntFlag):
    NONE = 0
    FIRST = 1
    SECOND = 2


class FloatSubclass(float):
    pass


class ComplexSubclass(complex):
    pass


@pytest.mark.parametrize("backend", ["cpu", "typetracer"])
def test_int_enum_ufunc_comparison_and_arithmetic(backend):
    array = ak.to_backend(ak.Array([0, 1, 2, 1]), backend)

    eq_forward = array == ParticleOrigin.SingleElec
    eq_reverse = ParticleOrigin.SingleElec == array
    assert eq_forward.layout.dtype == np.dtype(np.bool_)
    assert eq_reverse.layout.dtype == np.dtype(np.bool_)

    added = array + ParticleOrigin.SingleMuon
    assert added.layout.dtype == np.dtype(np.int64)

    if backend == "cpu":
        assert eq_forward.to_list() == [False, True, False, True]
        assert eq_reverse.to_list() == [False, True, False, True]
        assert added.to_list() == [2, 3, 4, 3]


def test_int_enum_jagged_and_option():
    array = ak.Array([[0, 1], None, [2]])
    assert (array == ParticleOrigin.SingleElec).to_list() == [
        [False, True],
        None,
        [False],
    ]
    assert (array & ParticleFlags.SECOND).to_list() == [[0, 0], None, [2]]


@pytest.mark.parametrize("backend", ["cpu", "typetracer"])
def test_numeric_subclass_weak_promotion_preserves_nep50(backend):
    int8_arr = ak.to_backend(np.array([1, 2, 3], dtype=np.int8), backend)
    assert (int8_arr + ParticleOrigin.SingleElec).layout.dtype == np.dtype(np.int8)
    assert (int8_arr + ParticleFlags.SECOND).layout.dtype == np.dtype(np.int8)

    if backend == "cpu":
        with pytest.raises(OverflowError):
            _ = int8_arr + ParticleOrigin.OverflowInt8

    f32_arr = ak.to_backend(np.array([1.0, 2.0], dtype=np.float32), backend)
    assert (f32_arr + FloatSubclass(1.5)).layout.dtype == np.dtype(np.float32)
    assert (f32_arr + ComplexSubclass(1.0 + 2.0j)).layout.dtype == np.dtype(
        np.complex64
    )
