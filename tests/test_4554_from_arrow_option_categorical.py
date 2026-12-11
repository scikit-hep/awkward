# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak

pytest.importorskip("pyarrow")
pytest.importorskip("pyarrow.parquet")

CONTENTS = {
    "bool": lambda: ak.contents.NumpyArray(np.array([True, False])),
    "int64": lambda: ak.contents.NumpyArray(np.array([3, 5], dtype=np.int64)),
    "string": lambda: ak.to_layout(["a", "b"]),
}


def option_categorical(content, index, parameters=None):
    return ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array(index, dtype=np.int64)),
        content,
        parameters={"__array__": "categorical", **(parameters or {})},
    )


@pytest.mark.parametrize("name", list(CONTENTS))
@pytest.mark.parametrize(
    "index",
    [[0, -1], [1, 0, -1, 1], [-1, -1], []],
    ids=["one", "many", "none", "empty"],
)
def test_roundtrip(name, index):
    array = ak.Array(option_categorical(CONTENTS[name](), index))
    expected = array.to_list()

    out = ak.from_arrow(ak.to_arrow(array))
    assert out.to_list() == expected
    assert out.layout.is_option
    assert out.layout.parameter("__array__") is None

    out = ak.from_arrow(ak.to_arrow(array, categorical_as_dictionary=True))
    assert out.to_list() == expected
    assert out.layout.is_option
    if len(index) > 0:
        assert out.layout.parameter("__array__") == "categorical"


@pytest.mark.parametrize("name", list(CONTENTS))
def test_roundtrip_other_parameters(name):
    array = ak.Array(option_categorical(CONTENTS[name](), [0, -1], {"foo": "bar"}))

    out = ak.from_arrow(ak.to_arrow(array))
    assert out.to_list() == array.to_list()
    assert out.layout.parameters == {"foo": "bar"}

    out = ak.from_arrow(ak.to_arrow(array, categorical_as_dictionary=True))
    assert out.to_list() == array.to_list()
    assert out.layout.parameters == {"__array__": "categorical", "foo": "bar"}


@pytest.mark.parametrize("name", list(CONTENTS))
def test_roundtrip_in_list(name):
    array = ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(np.array([0, 2, 2, 3], dtype=np.int64)),
            option_categorical(CONTENTS[name](), [0, -1, 1]),
        )
    )
    out = ak.from_arrow(ak.to_arrow(array))
    assert out.to_list() == array.to_list()


@pytest.mark.parametrize("name", list(CONTENTS))
def test_roundtrip_in_record(name):
    array = ak.Array(
        ak.contents.RecordArray(
            [option_categorical(CONTENTS[name](), [0, -1, 1])], ["x"]
        )
    )
    out = ak.from_arrow(ak.to_arrow_table(array))
    assert out.to_list() == array.to_list()


@pytest.mark.parametrize("name", list(CONTENTS))
def test_roundtrip_parquet(name, tmp_path):
    array = ak.Array(option_categorical(CONTENTS[name](), [0, -1, 1]))
    filename = tmp_path / "test.parquet"
    ak.to_parquet(array, filename)
    out = ak.from_parquet(filename)
    assert out.to_list() == array.to_list()
