# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


def strings(*items):
    offsets = np.cumsum([0] + [len(x) for x in items])
    return ak.contents.ListOffsetArray(
        ak.index.Index64(offsets),
        ak.contents.NumpyArray(
            np.frombuffer(b"".join(items), np.uint8), parameters={"__array__": "char"}
        ),
        parameters={"__array__": "string"},
    )


def char_data(array):
    return ak.to_packed(array, highlevel=False).content.data.tobytes()


def test_reported():
    array = ak.Array(strings(b"\x80"))
    assert ak.validity_error(array) == ""
    text = ak.to_json(array)
    assert text == '["\udc80"]'
    returned = ak.from_json(text)
    assert returned.tolist() == ["\udc80"]
    assert char_data(returned.layout) == b"\x80"


@pytest.mark.parametrize(
    "items",
    [
        [b"\x80"],
        [b"\xff", b"", b"abc"],
        [b"\xc3\xa9\x80", b"\xf0\x9f\x92\x80"],
        [b"a\x80b", b"\xed\xa0\x80"],
    ],
)
def test_roundtrip(items):
    array = ak.Array(strings(*items))
    returned = ak.from_json(ak.to_json(array))
    assert returned.tolist() == array.tolist()
    assert char_data(returned.layout) == b"".join(items)


def test_regular():
    layout = ak.contents.RegularArray(
        ak.contents.NumpyArray(
            np.frombuffer(b"\x80\xffab", np.uint8), parameters={"__array__": "char"}
        ),
        2,
        parameters={"__array__": "string"},
    )
    text = ak.to_json(layout)
    assert text == '["\udc80\udcff","ab"]'
    assert ak.from_json(text).tolist() == ["\udc80\udcff", "ab"]


def test_option_and_record():
    array = ak.zip({"x": ak.mask(strings(b"\x80", b"a"), [True, False]), "y": [1, 2]})
    text = ak.to_json(array)
    assert text == '[{"x":"\udc80","y":1},{"x":null,"y":2}]'
    assert ak.from_json(text).tolist() == [{"x": "\udc80", "y": 1}, {"x": None, "y": 2}]


def test_line_delimited():
    array = ak.Array(strings(b"\x80", b"\xfe"))
    text = ak.to_json(array, line_delimited=True)
    assert text == '"\udc80"\n"\udcfe"\n'
    assert ak.from_json(text, line_delimited=True).tolist() == ["\udc80", "\udcfe"]


@pytest.mark.parametrize("line_delimited", [False, True])
def test_file(tmp_path, line_delimited):
    array = ak.Array(strings(b"\x80", b"\xc3\xa9"))
    path = tmp_path / "out.json"
    ak.to_json(array, path, line_delimited=line_delimited)
    assert path.read_bytes().count(b"\x80") == 1
    returned = ak.from_json(path, line_delimited=line_delimited)
    assert returned.tolist() == ["\udc80", "é"]
    assert char_data(returned.layout) == b"\x80\xc3\xa9"


def test_empty():
    assert ak.to_json(strings()) == "[]"


def test_valid_strings_unchanged():
    array = ak.Array(["é", "\x7f", "\U0001f480", "\x00", '"\\\\udc80'])
    assert (
        ak.to_json(array)
        == '["\\u00e9","\\u007f","\\ud83d\\udc80","\\u0000","\\"\\\\\\\\udc80"]'
    )
