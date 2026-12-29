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
    with pytest.raises(TypeError, match="string or bytestring"):
        function(array, axis=axis, keepdims=keepdims)


@pytest.mark.parametrize("function", [ak.mean, ak.ptp, ak.var, ak.std])
@pytest.mark.parametrize("keepdims", [False, True])
@pytest.mark.parametrize("data", [[["abc", "d"], []], [["abc", "d"], [""]]])
def test_list_with_no_characters(function, keepdims, data):
    with pytest.raises(TypeError, match="string or bytestring"):
        function(ak.Array(data), axis=-1, keepdims=keepdims)


@pytest.mark.parametrize("function", [ak.mean, ak.ptp, ak.var, ak.std])
@pytest.mark.parametrize("axis", [None, -1])
@pytest.mark.parametrize("data", [["abc", "d"], [["abc", "d"], ["e"], []]])
def test_values(function, axis, data):
    with pytest.raises(TypeError, match="string or bytestring"):
        function(ak.Array(data), axis=axis)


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
