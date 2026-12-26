# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward.operations.ak_concatenate import enforce_concatenated_form


def union(contents, tags, index):
    return ak.contents.UnionArray(
        ak.index.Index8(np.asarray(tags, dtype=np.int8)),
        ak.index.Index64(np.asarray(index, dtype=np.int64)),
        [ak.to_layout(content) for content in contents],
    )


def check(layout, target, expected):
    result = enforce_concatenated_form(layout, target)
    assert result.form == target
    assert result.to_list() == expected
    assert ak.validity_error(result) == ""
    for forget_length in (False, True):
        traced = enforce_concatenated_form(
            layout.to_typetracer(forget_length=forget_length), target
        )
        assert traced.form == result.form
    return result


@pytest.mark.parametrize("reverse", [False, True])
def test_union_exact_matches_preserve_bool_and_int(reverse):
    layout = union([[7, 0], [True, False]], [0, 1, 0, 1], [0, 0, 1, 1])
    forms = [ak.forms.NumpyForm("bool"), ak.forms.NumpyForm("int64")]
    if reverse:
        forms.reverse()
    result = check(layout, ak.forms.UnionForm("i8", "i64", forms), [7, True, 0, False])
    assert [type(value) for value in result.to_list()] == [int, bool, int, bool]


def test_union_promotions_do_not_steal_exact_matches():
    layout = union([np.array([7], dtype=np.int32), [True]], [0, 1], [0, 0])
    target = ak.forms.UnionForm(
        "i8", "i64", [ak.forms.NumpyForm("bool"), ak.forms.NumpyForm("int64")]
    )
    result = check(layout, target, [7, True])
    assert [type(value) for value in result.to_list()] == [int, bool]


@pytest.mark.parametrize(
    "contents",
    [
        [[7, 8], [True, False]],
        [[[7], [8, 9]], [[True, False], []]],
        [[{"x": 7}, {"x": 8}], [{"x": True}, {"x": False}]],
        [[7, None], [True, None]],
    ],
)
def test_union_collapses_preserving_repeated_indices(contents):
    layout = union(contents, [1, 0, 1, 0, 0], [1, 0, 0, 1, 0])
    expected = ak.concatenate([ak.Array(layout)], mergebool=True)
    assert not expected.layout.is_union
    check(layout, expected.layout.form, expected.to_list())


def test_union_shrinks_but_remains_union():
    layout = union(
        [[7, 8], [True, False], ["a", "b"]], [2, 1, 0, 1, 2, 0], [1, 1, 0, 0, 0, 1]
    )
    expected = ak.concatenate([ak.Array(layout)], mergebool=True)
    assert len(expected.layout.contents) == 2
    check(layout, expected.layout.form, expected.to_list())


def test_union_empty_contents_and_unused_target():
    layout = union([np.array([], dtype=np.int64), [True]], [1, 1], [0, 0])
    target = ak.forms.UnionForm(
        "i8", "i64", [ak.to_layout(["a"]).form, ak.forms.NumpyForm("int64")]
    )
    check(layout, target, [1, 1])


def test_add_union_preserves_target_order_and_selected_tag():
    target = ak.forms.UnionForm(
        "i8", "i64", [ak.forms.NumpyForm("bool"), ak.forms.NumpyForm("int64")]
    )
    result = check(ak.to_layout([7, 8]), target, [7, 8])
    assert result.tags.data.tolist() == [1, 1]
    assert all(type(value) is int for value in result.to_list())


def test_incompatible_union_target_rejected():
    layout = union([[1], ["a"]], [0, 1], [0, 0])
    with pytest.raises(AssertionError, match="mergeable"):
        enforce_concatenated_form(layout, ak.forms.NumpyForm("int64"))


def test_dask_concatenate_union_partitions():
    dak = pytest.importorskip("dask_awkward")
    a = dak.from_awkward(ak.Array([1, True]), npartitions=1)
    b = dak.from_awkward(ak.Array([True, 1]), npartitions=1)
    result = dak.concatenate([a, b], axis=0).compute(scheduler="synchronous")
    assert result.to_list() == [1, 1, 1, 1]
    assert result.layout.form == ak.forms.NumpyForm("int64")
