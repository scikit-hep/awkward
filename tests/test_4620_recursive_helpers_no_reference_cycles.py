# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import types

import numpy as np

import awkward as ak


def awkward_functions_left_for_gc(function):
    """Functions defined in awkward that only the cyclic GC can free after calling ``function``."""
    function()  # warm up: first calls may fill caches
    gc.collect()
    gc.disable()
    gc.set_debug(gc.DEBUG_SAVEALL)
    try:
        function()
        gc.collect()
        return [
            obj.__qualname__
            for obj in gc.garbage
            if isinstance(obj, types.FunctionType)
            and obj.__module__.startswith("awkward")
        ]
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()


def test_from_numpy_leaves_no_cycle():
    data = np.arange(12.0).reshape(3, 4)
    assert (
        awkward_functions_left_for_gc(lambda: ak.from_numpy(data, regulararray=True))
        == []
    )
    masked = np.ma.MaskedArray(data, mask=False)
    assert awkward_functions_left_for_gc(lambda: ak.from_numpy(masked)) == []
    assert ak.from_numpy(masked).to_list() == data.tolist()


def test_with_field_and_setitem_leave_no_cycle():
    records = ak.Array([{"a": 1, "b": [1, 2]}, {"a": 2, "b": []}])

    def setitem():
        out = ak.Array(records)
        out["c"] = out.a + 1
        return out

    assert (
        awkward_functions_left_for_gc(lambda: ak.with_field(records, records.a, "c"))
        == []
    )
    assert awkward_functions_left_for_gc(setitem) == []
    assert setitem().c.to_list() == [2, 3]


def test_cartesian_leaves_no_cycle():
    one = ak.Array([[1, 2, 3], [], [4]])
    two = ak.Array([["a", "b"], ["c"], []])
    assert awkward_functions_left_for_gc(lambda: ak.cartesian([one, two])) == []
    assert (
        awkward_functions_left_for_gc(lambda: ak.cartesian([one, two], nested=True))
        == []
    )
    assert ak.cartesian([one, two]).to_list() == [
        [(1, "a"), (1, "b"), (2, "a"), (2, "b"), (3, "a"), (3, "b")],
        [],
        [],
    ]


def test_flatten_and_unflatten_leave_no_cycle():
    array = ak.Array([[1, 2], None, [3]])
    assert awkward_functions_left_for_gc(lambda: ak.flatten(array, axis=0)) == []
    assert ak.flatten(array, axis=0).to_list() == [[1, 2], [3]]
    nested = ak.Array([[1, 2, 3, 4], [5, 6]])
    assert (
        awkward_functions_left_for_gc(
            lambda: ak.unflatten(nested, [2, 2, 1, 1], axis=1)
        )
        == []
    )
    assert ak.unflatten(nested, [2, 2, 1, 1], axis=1).to_list() == [
        [[1, 2], [3, 4]],
        [[5], [6]],
    ]


def test_numpy_function_fallback_leaves_no_cycle():
    array = ak.Array(np.arange(5.0))
    assert awkward_functions_left_for_gc(lambda: np.cumsum(array)) == []


def test_form_with_unique_keys_leaves_no_cycle():
    form = ak.Array([{"x": [1, 2], "y": 1.5}]).layout.form
    assert (
        awkward_functions_left_for_gc(
            lambda: ak.forms.form.form_with_unique_keys(form, ("node",))
        )
        == []
    )
