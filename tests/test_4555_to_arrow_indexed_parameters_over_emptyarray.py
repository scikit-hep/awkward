import numpy as np
import pytest

import awkward as ak

pyarrow = pytest.importorskip("pyarrow")
pytest.importorskip("pyarrow.parquet")

CATEGORICAL = {"__array__": "categorical"}
DOC = {"__doc__": "x"}

OPTIONS = [
    {},
    {"categorical_as_dictionary": True},
    {"extensionarray": False},
    {"emptyarray_to": "float64"},
]


def indexed(content, parameters):
    return ak.contents.IndexedArray(
        ak.index.Index64(np.array([], dtype=np.int64)),
        content,
        parameters=parameters,
    )


def indexedoption(content, parameters):
    return ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array([-1], dtype=np.int64)),
        content,
        parameters=parameters,
    )


def emptyarray():
    return ak.contents.EmptyArray()


def numpyarray():
    return ak.contents.NumpyArray(np.array([], dtype=np.float64))


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("parameters", [CATEGORICAL, DOC])
@pytest.mark.parametrize("content", [emptyarray, numpyarray])
def test_indexedarray(content, parameters, options):
    array = ak.Array(indexed(content(), parameters))
    assert ak.is_valid(array)
    out = ak.to_arrow(array, **options)
    assert len(out) == 0
    assert ak.from_arrow(out).to_list() == []


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("parameters", [CATEGORICAL, DOC])
@pytest.mark.parametrize("content", [emptyarray, numpyarray])
def test_indexedoptionarray(content, parameters, options):
    array = ak.Array(indexedoption(content(), parameters))
    assert ak.is_valid(array)
    out = ak.to_arrow(array, **options)
    assert len(out) == 1
    assert out.null_count == 1


def test_indexedoptionarray_roundtrip():
    out = ak.to_arrow(indexedoption(emptyarray(), CATEGORICAL))
    assert ak.from_arrow(out).to_list() == [None]
    out = ak.to_arrow(indexedoption(emptyarray(), DOC))
    assert ak.from_arrow(out).to_list() == [None]


def test_types():
    for parameters in [None, CATEGORICAL, DOC]:
        out = ak.to_arrow(indexed(emptyarray(), parameters), extensionarray=False)
        assert out.type == pyarrow.null()
        out = ak.to_arrow(
            indexed(emptyarray(), parameters),
            extensionarray=False,
            emptyarray_to="float64",
        )
        assert out.type == pyarrow.float64()
        out = ak.to_arrow(indexed(numpyarray(), parameters), extensionarray=False)
        assert out.type == pyarrow.float64()


def test_numpyarray_keeps_other_parameters():
    out = ak.to_arrow(indexed(numpyarray(), DOC))
    assert ak.from_arrow(out).layout.parameter("__doc__") == "x"


@pytest.mark.parametrize("parameters", [CATEGORICAL, DOC])
def test_to_parquet_and_to_feather(tmp_path, parameters):
    array = ak.Array(indexedoption(emptyarray(), parameters))
    ak.to_parquet(array, tmp_path / "out.parquet")
    assert ak.from_parquet(tmp_path / "out.parquet").to_list() == [None]
    ak.to_feather(array, tmp_path / "out.feather")
    assert ak.from_feather(tmp_path / "out.feather").to_list() == [None]
