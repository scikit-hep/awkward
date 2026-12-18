# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import os
import shutil

import pytest

import awkward as ak

pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def test_interleaved_row_groups_and_order_independence(tmp_path):
    arr0 = ak.Array([0, 1, 2, 3])
    arr1 = ak.Array([4, 5, 6, 7])
    ak.to_parquet(arr0, tmp_path / "arr0.parquet", row_group_size=2)
    ak.to_parquet(arr1, tmp_path / "arr1.parquet", row_group_size=2)

    ak.to_parquet_dataset(tmp_path, filenames=["arr0.parquet", "arr1.parquet"])

    expected = [0, 1, 4, 5, 6, 7]
    from_list = ak.from_parquet(tmp_path, row_groups=[3, 0, 2])
    from_set = ak.from_parquet(tmp_path, row_groups={3, 0, 2})

    assert from_list.to_list() == expected
    assert from_set.to_list() == expected


def test_to_parquet_dataset_relocatable_and_missing_file_error(tmp_path):
    src_dir = tmp_path / "src"
    nested_dir = src_dir / "nested"
    nested_dir.mkdir(parents=True)

    ak.to_parquet(ak.Array([10, 11]), src_dir / "part1.parquet")
    ak.to_parquet(ak.Array([20, 21]), nested_dir / "part2.parquet")

    _, metadata_path = ak.to_parquet_dataset(
        src_dir, filenames=["part1.parquet", "nested/part2.parquet"]
    )
    meta = pq.read_metadata(metadata_path)
    assert meta.row_group(0).column(0).file_path == "part1.parquet"
    assert meta.row_group(1).column(0).file_path == "nested/part2.parquet"

    dst_dir = tmp_path / "moved"
    shutil.move(src_dir, dst_dir)

    reloaded = ak.from_parquet(dst_dir, row_groups=[1, 0])
    assert reloaded.to_list() == [10, 11, 20, 21]

    os.remove(dst_dir / "part1.parquet")
    with pytest.raises(FileNotFoundError, match=r"part1\.parquet"):
        ak.from_parquet(dst_dir, row_groups=[0])
