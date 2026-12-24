# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

empty = ak.Array(np.array([], dtype=np.bool_))


@pytest.mark.parametrize("axis", [None, -1])
def test_identity(axis):
    assert ak.max(empty, axis=axis, mask_identity=False) == np.False_
    assert ak.min(empty, axis=axis, mask_identity=False) == np.True_


def test_empty_lists():
    array = ak.Array([[True], [], [False]])
    assert ak.max(array, axis=-1, mask_identity=False).to_list() == [True, False, False]
    assert ak.min(array, axis=-1, mask_identity=False).to_list() == [True, True, False]


def test_initial():
    assert ak.max(empty, axis=None, initial=True, mask_identity=False) == np.True_
    assert ak.min(empty, axis=None, initial=False, mask_identity=False) == np.False_


def test_jax():
    pytest.importorskip("jax")
    ak.jax.register_and_check()

    empty_jax = ak.to_backend(empty, "jax")
    assert not ak.max(empty_jax, axis=None, mask_identity=False)
    assert ak.min(empty_jax, axis=None, mask_identity=False)

    array = ak.to_backend(ak.Array([[True], [], [False]]), "jax")
    out = ak.max(array, axis=-1, mask_identity=False)
    assert str(out.type) == "3 * bool"
    assert out.to_list() == [True, False, False]
    out = ak.min(array, axis=-1, mask_identity=False)
    assert str(out.type) == "3 * bool"
    assert out.to_list() == [True, True, False]
