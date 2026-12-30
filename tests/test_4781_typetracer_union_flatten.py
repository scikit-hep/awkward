# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.cupy import Cupy
from awkward._nplikes.shape import unknown_length

pytestmark = pytest.mark.thread_unsafe


def union_layout(kind="lists"):
    if kind == "nested":
        contents = [
            ak.Array([[[1, 2], []], [[3]]]).layout,
            ak.Array([[["x"]], [[], ["y", "z"]]]).layout,
        ]
    else:
        contents = [ak.Array([[1, 2], []]).layout, ak.Array([["x"], ["y", "z"]]).layout]
    tags = np.array([0, 1, 0, 1], dtype=np.int8)
    index = np.array([1, 0, 0, 1], dtype=np.int64)
    if kind == "sliced":
        contents = [
            ak.concatenate([ak.Array([[99]]), ak.Array(contents[0])])[1:].layout,
            ak.Array([["unused"], ["x"], ["y", "z"]])[1:].layout,
        ]
    elif kind == "empty":
        tags = tags[:0]
        index = index[:0]
    elif kind == "empty_lists":
        contents = [ak.Array([[1], []])[1:].layout, ak.Array([["x"], []])[1:].layout]
        tags = np.array([0, 1], dtype=np.int8)
        index = np.array([0, 0], dtype=np.int64)
    return ak.contents.UnionArray(
        ak.index.Index8(tags),
        ak.index.Index64(index),
        contents,
        parameters={"test": "union-flatten"},
    )


@pytest.mark.parametrize(
    "block_pointers", [False, True], ids=["no-cupy", "no-pointers"]
)
@pytest.mark.parametrize("forget_length", [False, True], ids=["known", "unknown"])
@pytest.mark.parametrize(
    "kind,axis",
    [
        ("lists", 1),
        ("lists", -1),
        ("sliced", 1),
        ("empty", 1),
        ("empty_lists", 1),
        ("nested", 1),
        ("nested", 2),
        ("nested", -1),
    ],
)
def test_typetracer_flatten_without_cupy_or_pointers(
    kind, axis, forget_length, block_pointers, monkeypatch
):
    layout = union_layout(kind)
    expected = ak.flatten(layout, axis=axis, highlevel=False)
    traced = layout.to_typetracer(forget_length=forget_length)

    def forbidden(*args, **kwargs):
        pytest.fail(
            "shape inference must not initialize CuPy or request buffer pointers"
        )

    monkeypatch.setattr(Cupy, "instance", classmethod(forbidden))
    if block_pointers:
        monkeypatch.setattr(ak.index.Index, "ptr", property(forbidden))
    result = ak.flatten(traced, axis=axis, highlevel=False)
    assert result.form == expected.form
    assert ak.backend(result) == "typetracer"
    assert result.parameters == expected.parameters
    if kind != "nested" or axis == 1:
        assert result.length is unknown_length


def test_concrete_union_flatten_values():
    assert ak.to_list(ak.flatten(union_layout(), axis=1)) == ["x", 1, 2, "y", "z"]


def test_typetracer_reports_structural_buffers_only():
    form = union_layout().form
    form.form_key = "union"
    form.contents[0].form_key = "numbers"
    form.contents[0].content.form_key = "number-data"
    form.contents[1].form_key = "strings"
    form.contents[1].content.form_key = "string-values"
    form.contents[1].content.content.form_key = "char-data"
    layout, report = ak.typetracer.typetracer_with_report(
        form, buffer_key="{form_key}-{attribute}"
    )
    result = ak.flatten(layout, axis=1, highlevel=False)
    assert result.length is unknown_length
    assert set(report.data_touched) == {
        "union-tags",
        "union-index",
        "numbers-offsets",
        "strings-offsets",
    }


@pytest.mark.parametrize("forget_length", [False, True])
def test_union_flatten_inside_outer_list(forget_length):
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 4])), union_layout()
    )
    expected = ak.flatten(layout, axis=2, highlevel=False)
    result = ak.flatten(
        layout.to_typetracer(forget_length=forget_length), axis=2, highlevel=False
    )
    assert result.form == expected.form
    if not forget_length:
        assert result.length == expected.length


@pytest.mark.parametrize("forget_length", [False, True])
def test_flattened_offset_shape(forget_length):
    layout = union_layout()
    traced = layout.to_typetracer(forget_length=forget_length)
    offsets, result = traced._offsets_and_flattened(1, 1)
    if forget_length:
        assert offsets.length is unknown_length
    else:
        assert offsets.length == layout.length + 1
    assert result.tags.length is unknown_length
    assert result.index.length is unknown_length
