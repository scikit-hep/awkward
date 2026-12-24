# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import awkward as ak


def test_typetracer():
    strings = ak.to_backend(ak.Array(["abc", "d"]), "typetracer")
    assert str(strings[0].type) == "## * char"
    bytestrings = ak.to_backend(ak.Array([b"abc", b"d"]), "typetracer")
    assert str(bytestrings[0].type) == "## * byte"
    records = ak.to_backend(ak.Array([{"x": "abc"}]), "typetracer")
    assert str(records.x[0].type) == "## * char"


def test_cpu():
    assert ak.Array(["abc", "d"])[0] == "abc"
    assert ak.Array([b"abc", b"d"])[0] == b"abc"
    assert ak.Array([{"x": "abc"}])[0].x == "abc"


def test_typetracer_touches_characters():
    layout = ak.Array(["abc", "d"]).layout
    tracer, report = ak.typetracer.typetracer_with_report(layout.form_with_key())
    ak.Array(tracer)[0]
    assert sorted(report.data_touched) == ["node0", "node1"]
