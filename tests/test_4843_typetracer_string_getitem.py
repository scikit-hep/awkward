# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


@pytest.mark.parametrize(
    ("data", "param"),
    [(["abc", "de"], "char"), ([b"abc", b"de"], "byte")],
)
def test_getitem_integer(data, param):
    array = ak.to_backend(ak.Array(data), "typetracer")
    result = array[0]
    assert isinstance(result, ak.Array)
    assert ak.backend(result) == "typetracer"
    assert isinstance(result.layout, ak.contents.NumpyArray)
    assert result.layout.parameter("__array__") == param
    assert result.layout.dtype == "uint8"

    assert isinstance(array[-1], ak.Array)
    assert isinstance(array.layout[0], ak.contents.NumpyArray)


@pytest.mark.parametrize("data", [["abc", "de"], [b"abc", b"de"]])
def test_report_touches_data(data):
    array, report = ak.typetracer.typetracer_with_report(
        ak.to_layout(data).form_with_key(), highlevel=True
    )
    result = array[0]
    assert result.layout.parameter("__array__") in ("char", "byte")
    assert set(report.data_touched) == {"node0", "node1"}


def test_record_field():
    array = ak.to_backend(ak.Array([{"x": "abc"}, {"x": "de"}]), "typetracer")
    assert array[0]["x"].layout.parameter("__array__") == "char"
    assert array[0, "x"].layout.parameter("__array__") == "char"
    assert array["x"][1].layout.parameter("__array__") == "char"


def test_nested_list_of_strings():
    array = ak.to_backend(ak.Array([["abc", "de"], []]), "typetracer")
    result = array[0, 1]
    assert result.layout.parameter("__array__") == "char"
    assert array[0].layout.parameter("__array__") == "string"


def test_eager_unchanged():
    array = ak.Array(["abc", "de"])
    assert array[0] == "abc"
    assert ak.Array([b"abc"])[0] == b"abc"
    assert ak.Array([{"x": "abc"}])[0]["x"] == "abc"
