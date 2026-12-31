import pytest

import awkward as ak

empty_inputs = [
    ak.Array(["abc"])[:0],
    ak.Array([""]),
    ak.Array([None, "abc"])[:1],
    ak.Array([b"abc"])[:0],
    ak.Array([b""]),
]


@pytest.mark.parametrize("function", [ak.mean, ak.ptp, ak.var, ak.std])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("axis", [None, -1])
@pytest.mark.parametrize("array", empty_inputs)
def test_no_characters(array, axis, keepdims, function):
    result = function(array, axis=axis, keepdims=keepdims)
    assert result.to_list() == ([[]] if keepdims else [])


@pytest.mark.parametrize("function", [ak.mean, ak.ptp, ak.var, ak.std])
def test_list_with_no_characters(function):
    array = ak.Array([["abc", "d"], []])
    result = function(array, axis=-1)
    assert result.to_list()[1] == []
    assert len(result.to_list()[0]) == 3

    result = function(array, axis=-1, keepdims=True)
    assert result.to_list()[1] == [[]]

    array = ak.Array([["abc", "d"], [""]])
    assert function(array, axis=-1).to_list()[1] == []


def test_values():
    array = ak.Array(["abc", "d"])
    for axis in [None, -1]:
        assert ak.mean(array, axis=axis).to_list() == [98.5, 98.0, 99.0]
        assert ak.ptp(array, axis=axis).to_list() == [3, 0, 0]
        assert ak.var(array, axis=axis).to_list() == [2.25, 0.0, 0.0]
        assert ak.std(array, axis=axis).to_list() == [1.5, 0.0, 0.0]

    array = ak.Array([["abc", "d"], ["e"], []])
    assert ak.mean(array, axis=-1).to_list() == [[98.5, 98.0, 99.0], [101.0], []]
    assert ak.ptp(array, axis=-1).to_list() == [[3, 0, 0], [0], []]
    assert ak.var(array, axis=-1).to_list() == [[2.25, 0.0, 0.0], [0.0], []]
    assert ak.std(array, axis=-1).to_list() == [[1.5, 0.0, 0.0], [0.0], []]
    assert ak.mean(array, axis=None).to_list() == pytest.approx([298 / 3, 98.0, 99.0])
    assert ak.var(array, axis=None).to_list() == pytest.approx(
        [ak.var(ak.Array([97, 100, 101])), 0.0, 0.0]
    )


def test_weight_with_more_dimensions():
    x = ak.Array([1.0, 2.0])
    weight = ak.Array([[1.0, 1.0], [2.0]])
    assert ak.mean(x, weight=weight) == pytest.approx(1.5)
    assert ak.mean(x, weight=weight, axis=-1).to_list() == [1.0, 2.0]
    assert ak.mean(x, weight=weight, keepdims=True).to_list() == [[1.5]]
    assert ak.var(x, weight=weight) == pytest.approx(0.25)
    assert ak.var(x, weight=weight, keepdims=True).to_list() == [[0.25]]
    assert ak.std(x, weight=weight) == pytest.approx(0.5)
    assert ak.std(x, weight=weight, keepdims=True).to_list() == [[0.5]]


def test_numeric_unchanged():
    array = ak.Array([[1.0, 2.0, 3.0], [], [4.0]])
    assert ak.mean(array, axis=-1).to_list()[0] == 2.0
    assert ak.mean(array, axis=None) == 2.5
    assert ak.ptp(array, axis=-1).to_list() == [2.0, None, 0.0]
    assert ak.ptp(array, axis=None) == 3.0
    assert ak.var(array, axis=None) == pytest.approx(1.25)
    assert ak.std(array, axis=-1).to_list()[2] == 0.0
