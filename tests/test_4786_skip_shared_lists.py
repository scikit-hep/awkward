# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def lists(offsets, content, parameters=None):
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.asarray(offsets)),
            ak.to_layout(content),
            parameters=parameters,
        )
    )


def test_shared_lists():
    x = ak.Array([[1.0, 2.0, 3.0], [], [4.0, 5.0]])
    same = ak.Array(
        ak.contents.ListOffsetArray(x.layout.offsets, ak.to_layout([1.0] * 5))
    )
    equal = lists([0, 3, 3, 5], [1.0] * 5)
    assert (x + same).to_list() == [[2, 3, 4], [], [5, 6]]
    assert (x + equal).to_list() == [[2, 3, 4], [], [5, 6]]
    assert (x * 2).to_list() == [[2, 4, 6], [], [8, 10]]
    assert np.negative(x).to_list() == [[-1, -2, -3], [], [-4, -5]]
    assert [y.to_list() for y in np.divmod(x, 2)] == [
        [[0, 1, 1], [], [2, 2]],
        [[1, 0, 1], [], [0, 1]],
    ]

    nested = ak.unflatten(x, [2, 1])
    assert (nested + nested).to_list() == [[[2, 4, 6], []], [[8, 10]]]

    flat = ak.Array([1.0, 2.0, 3.0])
    assert (flat > 1).to_list() == [False, True, True]
    assert (flat + flat).to_list() == [2, 4, 6]


def test_below_shared_lists():
    indexed = lists(
        [0, 2, 3],
        ak.contents.IndexedArray(
            ak.index.Index64(np.array([2, 1, 0])),
            ak.contents.NumpyArray(np.array([1.0, 2.0, 3.0])),
        ),
    )
    assert (indexed * 2).to_list() == [[6, 4], [2]]
    optional = ak.Array([[1.0, None], [3.0]])
    assert (optional + lists([0, 2, 3], [1.0, 2.0, 3.0])).to_list() == [
        [2, None],
        [6],
    ]

    nested = lists([0, 2, 3], ak.unflatten(np.arange(5.0), [2, 0, 3]))
    regrouped = lists([0, 2, 3], ak.unflatten(np.arange(5.0), [1, 1, 3]))
    with pytest.raises(ValueError, match="cannot broadcast nested list"):
        nested + regrouped


def test_lists_that_need_broadcasting():
    x = ak.Array([[1.0, 2.0, 3.0], [], [4.0, 5.0]])
    assert (x + ak.Array([10.0, 20.0, 30.0])).to_list() == [[11, 12, 13], [], [34, 35]]
    assert (ak.Array([1.0]) + ak.Array([1.0, 2.0, 3.0])).to_list() == [2, 3, 4]
    with pytest.raises(ValueError):
        x + ak.Array([[1.0], [2.0, 3.0], [4.0]])
    with pytest.raises(ValueError):
        ak.Array([1.0, 2.0]) + ak.Array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="cannot broadcast records"):
        ak.Array([1.0, 2.0]) + ak.Record({"x": 1.0})

    past_last_offset = lists([0, 2, 3], [1.0, 2.0, 3.0, 4.0, 5.0])
    result = past_last_offset + 1
    assert result.to_list() == [[2, 3], [4]]
    assert result.layout.content.length == 3

    not_from_zero = x[1:] + 1
    assert not_from_zero.to_list() == [[], [5, 6]]
    assert not_from_zero.layout.offsets.data.tolist() == [0, 0, 2]


def test_list_parameters():
    jets = lists([0, 2, 3], [1.0, 2.0, 3.0], {"__doc__": "jet pt"})
    same = lists([0, 2, 3], [1.0, 2.0, 3.0], {"__doc__": "jet pt"})
    other = lists([0, 2, 3], [1.0, 2.0, 3.0], {"__doc__": "jet eta"})
    assert (jets + same).layout.parameters == {"__doc__": "jet pt"}
    assert (jets + other).layout.parameters == {}
    assert (jets * 2).layout.parameters == {"__doc__": "jet pt"}

    behavior = {(np.add, "Pair", "Pair"): lambda x, y: ak.Array([[0.0]] * len(x))}
    pairs = ak.with_parameter(
        ak.Array([[1.0, 2.0], [3.0]]), "__list__", "Pair", behavior=behavior
    )
    assert (pairs + pairs).to_list() == [[0.0], [0.0]]
    assert (ak.Array(["a", "b"]) == "a").to_list() == [True, False]


def test_typetracer_and_named_axes():
    x = ak.Array([[1.0, 2.0, 3.0], [], [4.0, 5.0]])
    typetracer = ak.Array(x.layout.to_typetracer(forget_length=True))
    assert (typetracer + typetracer).type == typetracer.type

    named = ak.with_named_axis(x, ("events", "jets"))
    assert (named * 2).named_axis == {"events": 0, "jets": 1}
    assert (named + x).named_axis == {"events": 0, "jets": 1}
    with pytest.raises(ValueError, match="incompatible"):
        named + ak.with_named_axis(x, ("evts", "jets"))


def test_functions_that_skip_shared_lists():
    x = ak.Array([[1.0, -2.0, 3.0], [], [4.0, float("nan")]])
    y = ak.Array(ak.contents.ListOffsetArray(x.layout.offsets, ak.to_layout([1.0] * 5)))
    mask = x > 0

    zipped = ak.zip({"x": x, "y": y})
    assert str(zipped.type) == "3 * var * {x: float64, y: float64}"
    assert zipped[:2].to_list() == [
        [{"x": 1, "y": 1}, {"x": -2, "y": 1}, {"x": 3, "y": 1}],
        [],
    ]
    assert ak.where(mask, x, y).to_list()[:2] == [[1, 1, 3], []]
    assert ak.mask(y, mask).to_list() == [[1, None, 1], [], [1, None]]
    assert ak.isclose(x, x).to_list()[:2] == [[True, True, True], []]
    assert ak.with_field(ak.zip({"x": x}), y, "y").fields == ["x", "y"]
    assert [a.to_list() for a in ak.broadcast_arrays(y, y)] == [y.to_list()] * 2
    assert ak.nan_to_num(x, nan=y).to_list() == [[1, -2, 3], [], [4, 1]]


@pytest.mark.parametrize(
    ("depth_limit", "expected"),
    [
        (1, "3 * {x: var * float64, y: var * float64}"),
        (2, "3 * var * {x: float64, y: float64}"),
        (None, "3 * var * {x: float64, y: float64}"),
    ],
)
def test_zip_depth_limit(depth_limit, expected):
    x = ak.Array([[1.0, 2.0, 3.0], [], [4.0, 5.0]])
    assert str(ak.zip({"x": x, "y": x}, depth_limit=depth_limit).type) == expected
