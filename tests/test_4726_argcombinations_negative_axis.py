import pytest

import awkward as ak


@pytest.mark.parametrize("replacement", [False, True])
@pytest.mark.parametrize(("negaxis", "posaxis"), [(-1, 2), (-2, 1), (-3, 0)])
def test_depth_3(negaxis, posaxis, replacement):
    array = ak.Array([[[1, 2], [3]], [], [[4], [5], [6]]])
    expected = ak.argcombinations(array, 2, axis=posaxis, replacement=replacement)
    result = ak.argcombinations(array, 2, axis=negaxis, replacement=replacement)
    assert result.tolist() == expected.tolist()
    assert result.type == expected.type


def test_depth_3_values():
    array = ak.Array([[[1, 2], [3]], [[4], [5], [6]]])
    assert ak.argcombinations(array, 2, axis=-2).tolist() == [
        [(0, 1)],
        [(0, 1), (0, 2), (1, 2)],
    ]


def test_depth_2():
    array = ak.Array([[1, 2], [3]])
    assert ak.argcombinations(array, 2, axis=-2).tolist() == [(0, 1)]
    assert ak.argcombinations(array, 3, axis=-2, replacement=True).tolist() == [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]


def test_n_3_fields():
    array = ak.Array([[[1, 2], [3]], [[4], [5], [6]]])
    assert ak.argcombinations(array, 3, axis=-2, fields=["a", "b", "c"]).tolist() == [
        [],
        [{"a": 0, "b": 1, "c": 2}],
    ]


def test_empty():
    array = ak.Array([[[1, 2], [3]], [[4], [5], [6]]])[:0]
    assert ak.argcombinations(array, 2, axis=-2).tolist() == []
    assert str(ak.argcombinations(array, 2, axis=-2).type) == str(
        ak.argcombinations(array, 2, axis=1).type
    )


def test_option():
    array = ak.Array([[[1, 2], [3]], None, [[4], None, [6]]])
    assert (
        ak.argcombinations(array, 2, axis=-2).tolist()
        == ak.argcombinations(array, 2, axis=1).tolist()
        == [[(0, 1)], None, [(0, 1), (0, 2), (1, 2)]]
    )


def test_record():
    array = ak.Array([{"x": [[1, 2], [3]], "y": [[1, 2, 3]]}])
    assert (
        ak.argcombinations(array, 2, axis=-2).tolist()
        == ak.argcombinations(array, 2, axis=1).tolist()
        == [([(0, 1)], [])]
    )


def test_consistent_with_combinations():
    array = ak.Array([[[1, 2], [3]], [[4], [5], [6]]])
    indexes = ak.argcombinations(array, 2, axis=-2)
    expected = ak.combinations(array, 2, axis=-2)
    assert array[indexes["0"]].tolist() == expected["0"].tolist()
    assert array[indexes["1"]].tolist() == expected["1"].tolist()
