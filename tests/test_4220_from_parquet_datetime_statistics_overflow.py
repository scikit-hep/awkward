# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

pytest.importorskip("pyarrow.parquet")


@pytest.mark.parametrize(
    "array",
    [
        np.array(["NaT"], dtype="datetime64[ms]"),
        np.array(["NaT"], dtype="datetime64[us]"),
        np.array(["20000-01-01"], dtype="datetime64[us]"),
        np.array(["20000-01-01"], dtype="datetime64[ms]"),
        np.array(["2000-01-01", "NaT", "2001-01-01"], dtype="datetime64[us]"),
        np.array(["NaT"], dtype="datetime64[ns]"),
    ],
)
def test_roundtrip(tmp_path, array):
    filename = tmp_path / "test.parquet"
    ak.to_parquet(ak.Array(array), filename)
    result = ak.from_parquet(filename)
    np.testing.assert_array_equal(ak.to_numpy(result), array)


def test_roundtrip_option(tmp_path):
    array = ak.Array(np.array(["NaT", "2000-01-01"], dtype="datetime64[ms]"))
    array = ak.concatenate([array, [None]])
    filename = tmp_path / "test.parquet"
    ak.to_parquet(array, filename)
    result = ak.from_parquet(filename)
    assert result.type == array.type
    assert ak.is_none(result).tolist() == [False, False, True]
    np.testing.assert_array_equal(ak.to_numpy(result[:2]), ak.to_numpy(array[:2]))


def test_roundtrip_nested_record(tmp_path):
    array = ak.Array(
        [
            {"x": np.array(["NaT", "2000-01-01"], dtype="datetime64[us]"), "y": 1},
            {"x": np.array([], dtype="datetime64[us]"), "y": 2},
        ]
    )
    filename = tmp_path / "test.parquet"
    ak.to_parquet(array, filename, row_group_size=1)
    result = ak.from_parquet(filename)
    assert result.type == array.type
    assert result.y.tolist() == [1, 2]
    np.testing.assert_array_equal(
        ak.to_numpy(ak.flatten(result.x)), ak.to_numpy(ak.flatten(array.x))
    )


def test_metadata_from_parquet(tmp_path):
    filename = tmp_path / "test.parquet"
    ak.to_parquet(ak.Array(np.array(["NaT"], dtype="datetime64[ms]")), filename)
    meta = ak.metadata_from_parquet(filename)
    assert meta["num_rows"] == 1
    assert meta["uuid"] is not None
