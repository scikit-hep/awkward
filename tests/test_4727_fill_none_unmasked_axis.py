# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


import numpy as np
import pytest

import awkward as ak


def lists_with_none():
    return ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0, 2, 3], dtype=np.int64)),
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, -1, 1], dtype=np.int64)),
            ak.contents.NumpyArray(np.array([1, 2], dtype=np.int64)),
        ),
    )


def test_axis0_does_not_fill_inner_option():
    array = ak.Array(ak.contents.UnmaskedArray(lists_with_none()))
    result = ak.fill_none(array, 0, axis=0)
    assert result.tolist() == [[1, None], [2]]
    assert str(result.type) == "2 * var * ?int64"


def test_axis0_matches_indexedoptionarray():
    unmasked = ak.Array(ak.contents.UnmaskedArray(lists_with_none()))
    indexed = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, 1], dtype=np.int64)), lists_with_none()
        )
    )
    assert (
        ak.fill_none(unmasked, 0, axis=0).tolist()
        == ak.fill_none(indexed, 0, axis=0).tolist()
    )


def test_axis1_fills_inner_option():
    array = ak.Array(ak.contents.UnmaskedArray(lists_with_none()))
    assert ak.fill_none(array, 0, axis=1).tolist() == [[1, 0], [2]]
    assert ak.fill_none(array, 0, axis=-1).tolist() == [[1, 0], [2]]


def test_axis_none_fills_all():
    array = ak.Array(ak.contents.UnmaskedArray(lists_with_none()))
    result = ak.fill_none(array, 0, axis=None)
    assert result.tolist() == [[1, 0], [2]]
    assert str(result.type) == "2 * var * int64"


def test_regulararray_content():
    array = ak.Array(
        ak.contents.UnmaskedArray(
            ak.contents.RegularArray(
                ak.contents.IndexedOptionArray(
                    ak.index.Index64(np.array([0, -1, 1, 2], dtype=np.int64)),
                    ak.contents.NumpyArray(np.array([1, 2, 3], dtype=np.int64)),
                ),
                2,
            )
        )
    )
    assert ak.fill_none(array, 0, axis=0).tolist() == [[1, None], [2, 3]]
    assert ak.fill_none(array, 0, axis=1).tolist() == [[1, 0], [2, 3]]


def test_record_content():
    array = ak.Array(
        ak.contents.UnmaskedArray(
            ak.contents.RecordArray(
                [
                    ak.contents.IndexedOptionArray(
                        ak.index.Index64(np.array([0, -1], dtype=np.int64)),
                        ak.contents.NumpyArray(np.array([1], dtype=np.int64)),
                    )
                ],
                ["x"],
            )
        )
    )
    assert ak.fill_none(array, 0, axis=0).tolist() == [{"x": 1}, {"x": None}]


def test_numpy_content():
    array = ak.Array(
        ak.contents.UnmaskedArray(
            ak.contents.NumpyArray(np.array([1, 2], dtype=np.int64))
        )
    )
    result = ak.fill_none(array, 0, axis=0)
    assert result.tolist() == [1, 2]
    assert str(result.type) == "2 * int64"


def test_empty():
    array = ak.Array(ak.contents.UnmaskedArray(lists_with_none()[:0]))
    result = ak.fill_none(array, 0, axis=0)
    assert result.tolist() == []
    assert str(result.type) == "0 * var * ?int64"


def test_typetracer():
    array = ak.Array(ak.contents.UnmaskedArray(lists_with_none()))
    result = ak.fill_none(ak.to_backend(array, "typetracer"), 0, axis=0)
    assert str(result.type) == "2 * var * ?int64"


@pytest.mark.filterwarnings("ignore::awkward.errors.ExperimentalWarning")
def test_top_k():
    unmasked = ak.Array(ak.contents.UnmaskedArray(lists_with_none()))
    indexed = ak.Array(
        ak.contents.IndexedOptionArray(
            ak.index.Index64(np.array([0, 1], dtype=np.int64)), lists_with_none()
        )
    )
    result = ak.top_k(unmasked, 1, axis=0)
    expected = ak.top_k(indexed, 1, axis=0)
    assert result.values.tolist() == expected.values.tolist()
    assert result.indices.tolist() == expected.indices.tolist()
