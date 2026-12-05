# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc

import numpy as np

import awkward as ak


def cyclic_garbage(function):
    """Number of objects that only the cyclic GC can free after calling ``function``."""
    function()  # warm up: first calls may fill caches
    gc.collect()
    gc.disable()
    try:
        function()
        return gc.collect()
    finally:
        gc.enable()


def test_from_numpy_leaves_no_cycle():
    data = np.arange(12.0).reshape(3, 4)
    assert cyclic_garbage(lambda: ak.from_numpy(data, regulararray=True)) == 0
    masked = np.ma.MaskedArray(data, mask=False)
    assert cyclic_garbage(lambda: ak.from_numpy(masked)) == 0
    assert ak.from_numpy(masked).to_list() == data.tolist()


def test_with_field_and_setitem_leave_no_cycle():
    records = ak.Array([{"a": 1, "b": [1, 2]}, {"a": 2, "b": []}])

    def setitem():
        out = ak.Array(records)
        out["c"] = out.a + 1
        return out

    assert cyclic_garbage(lambda: ak.with_field(records, records.a, "c")) == 0
    assert cyclic_garbage(setitem) == 0
    assert setitem().c.to_list() == [2, 3]


def test_cartesian_leaves_no_cycle():
    one = ak.Array([[1, 2, 3], [], [4]])
    two = ak.Array([["a", "b"], ["c"], []])
    assert cyclic_garbage(lambda: ak.cartesian([one, two])) == 0
    assert cyclic_garbage(lambda: ak.cartesian([one, two], nested=True)) == 0
    assert ak.cartesian([one, two]).to_list() == [
        [(1, "a"), (1, "b"), (2, "a"), (2, "b"), (3, "a"), (3, "b")],
        [],
        [],
    ]


def test_flatten_and_unflatten_leave_no_cycle():
    array = ak.Array([[1, 2], None, [3]])
    assert cyclic_garbage(lambda: ak.flatten(array, axis=0)) == 0
    assert ak.flatten(array, axis=0).to_list() == [[1, 2], [3]]
    nested = ak.Array([[1, 2, 3, 4], [5, 6]])
    assert cyclic_garbage(lambda: ak.unflatten(nested, [2, 2, 1, 1], axis=1)) == 0
    assert ak.unflatten(nested, [2, 2, 1, 1], axis=1).to_list() == [
        [[1, 2], [3, 4]],
        [[5], [6]],
    ]


def test_numpy_function_fallback_leaves_no_cycle():
    array = ak.Array(np.arange(5.0))
    assert cyclic_garbage(lambda: np.cumsum(array)) == 0


def test_form_with_unique_keys_leaves_no_cycle():
    form = ak.Array([{"x": [1, 2], "y": 1.5}]).layout.form
    assert (
        cyclic_garbage(lambda: ak.forms.form.form_with_unique_keys(form, ("node",)))
        == 0
    )
