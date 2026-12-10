# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

pyarrow = pytest.importorskip("pyarrow")


def empty_list():
    return ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([0], np.int64)),
        ak.contents.NumpyArray(np.array([], np.int64)),
    )


def empty_contents():
    return {
        "list": empty_list(),
        "listarray": ak.contents.ListArray(
            ak.index.Index64(np.array([], np.int64)),
            ak.index.Index64(np.array([], np.int64)),
            ak.contents.NumpyArray(np.array([], np.int64)),
        ),
        "string": ak.to_layout(ak.Array(["x"])[0:0]),
        "bytestring": ak.to_layout(ak.Array([b"x"])[0:0]),
        "regular": ak.contents.RegularArray(
            ak.contents.NumpyArray(np.array([], np.int64)), 2, zeros_length=0
        ),
        "numpy": ak.contents.NumpyArray(np.array([], np.float64)),
        "record_of_list": ak.contents.RecordArray([empty_list()], ["x"]),
        "list_of_list": ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([0], np.int64)), empty_list()
        ),
    }


@pytest.mark.parametrize("name", list(empty_contents()))
@pytest.mark.parametrize("length", [0, 1, 3])
@pytest.mark.parametrize("extensionarray", [False, True])
def test_to_arrow(name, length, extensionarray):
    content = empty_contents()[name]
    layout = ak.contents.IndexedOptionArray(
        ak.index.Index64(np.full(length, -1, np.int64)), content
    )
    array = ak.Array(layout)

    out = ak.to_arrow(array, extensionarray=extensionarray)
    out.validate(full=True)
    assert len(out) == length
    assert out.null_count == length
    assert out.to_pylist() == [None] * length

    returned = ak.from_arrow(out)
    assert returned.to_list() == [None] * length
    if extensionarray:
        assert returned.type == array.type


def test_issue_example():
    array = ak.concatenate([ak.Array([None]), ak.Array([[1]])[0:0]])
    assert str(array.type) == "1 * option[var * int64]"

    out = ak.to_arrow(array)
    assert out.to_pylist() == [None]
    returned = ak.from_arrow(out)
    assert returned.to_list() == [None]
    assert returned.type == array.type


@pytest.mark.parametrize("value", ["x", b"x"])
def test_strings(value):
    array = ak.concatenate([ak.Array([None]), ak.Array([value])[0:0]])
    returned = ak.from_arrow(ak.to_arrow(array))
    assert returned.to_list() == [None]
    assert returned.type == array.type


def test_nested_in_record():
    inner = ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array([-1, -1], np.int64)), empty_list()
    )
    array = ak.Array(
        ak.contents.RecordArray(
            [inner, ak.contents.NumpyArray(np.array([1, 2], np.int64))], ["x", "y"]
        )
    )
    returned = ak.from_arrow(ak.to_arrow(array))
    assert returned.to_list() == [{"x": None, "y": 1}, {"x": None, "y": 2}]
    assert returned.type == array.type


def test_to_parquet(tmp_path):
    pytest.importorskip("pyarrow.parquet")
    array = ak.concatenate([ak.Array([None, None]), ak.Array([[1]])[0:0]])
    path = tmp_path / "test.parquet"
    ak.to_parquet(array, path)
    returned = ak.from_parquet(path)
    assert returned.to_list() == [None, None]
    assert returned.type == array.type
