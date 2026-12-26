import pytest

import awkward as ak

pytest.importorskip("pyarrow")


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize("axis", [0, -1])
@pytest.mark.parametrize(
    "array",
    [
        ak.Array(["a", None, "b"]),
        ak.Array(["b", None, "a", None]),
        ak.Array(["b", "a", "b", None])[:3],  # option type, no missing values
        ak.Array([None, None, "a"])[:2],  # only missing values
        ak.Array(["a", None])[:0],  # empty
    ],
)
def test_flat(array, axis, ascending, stable):
    categorical = ak.str.to_categorical(array)
    assert categorical.layout.is_option
    expected = ak.argsort(array, axis=axis, ascending=ascending, stable=stable)
    result = ak.argsort(categorical, axis=axis, ascending=ascending, stable=stable)
    assert result.tolist() == expected.tolist()
    assert not ak.is_categorical(result)


def test_reported():
    categorical = ak.str.to_categorical(ak.Array(["a", None, "b"]))
    assert ak.argsort(categorical).tolist() == [0, 2, 1]
    assert ak.argsort(categorical, ascending=False).tolist() == [2, 0, 1]
    assert ak.argsort(categorical, stable=False).tolist() == [0, 2, 1]


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_nested(axis, ascending):
    strings = ak.Array(["b", None, "a", "c", None])
    array = ak.unflatten(strings, [3, 0, 2])
    categorical = ak.unflatten(ak.str.to_categorical(strings), [3, 0, 2])
    expected = ak.argsort(array, axis=axis, ascending=ascending)
    result = ak.argsort(categorical, axis=axis, ascending=ascending)
    assert result.tolist() == expected.tolist()
    assert not ak.is_categorical(result[2])


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize(
    ("array", "expected"),
    [
        (ak.Array(["a", None, "b"]), [0, 2, 1]),
        (ak.Array([b"a", None, b"b"]), [0, 2, 1]),
        (ak.Array(["b", None, "a", None]), [2, 0, 1, 3]),
        (ak.Array([None, "b", "a"]), [2, 1, 0]),
    ],
)
def test_strings_with_missing_values(array, expected, ascending):
    # The categorical arrays above argsort their strings.
    if not ascending:
        nonnull = [i for i in expected if array[i] is not None]
        nulls = [i for i in expected if array[i] is None]
        expected = nonnull[::-1] + nulls
    assert ak.argsort(array, ascending=ascending).tolist() == expected
    nested = ak.Array([array.tolist(), [], array.tolist()])
    assert ak.argsort(nested, axis=1, ascending=ascending).tolist() == [
        expected,
        [],
        expected,
    ]


def test_option_outside_list():
    # A categorical option node above lists: the argsort at axis=1 puts the
    # missing values of the option node into the result.
    layout = ak.contents.IndexedOptionArray(
        ak.index.Index64([0, -1, 1]),
        ak.to_layout([[3, 1, 2], [5, 4]]),
        parameters={"__array__": "categorical"},
    )
    result = ak.argsort(layout, axis=1)
    assert result.tolist() == [[1, 2, 0], None, [1, 0]]
    assert not ak.is_categorical(result)


def test_sort_keeps_categorical():
    categorical = ak.str.to_categorical(ak.Array(["b", None, "a"]))
    result = ak.sort(categorical)
    assert result.tolist() == ["a", "b", None]
    assert ak.is_categorical(result)


def test_other_parameters_kept():
    array = ak.with_parameter(ak.Array([3, None, 1]), "foo", "bar")
    result = ak.argsort(array)
    assert result.tolist() == [2, 0, 1]
    assert result.layout.parameter("foo") == "bar"
