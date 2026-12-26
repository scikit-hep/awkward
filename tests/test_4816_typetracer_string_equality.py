# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward.typetracer import typetracer_with_report


@pytest.mark.parametrize("forget_length", [False, True])
@pytest.mark.parametrize(
    "array, other",
    [
        (ak.Array(["one", "two", "three"]), "two"),
        (ak.Array(["one", "two", "three"]), ak.Array(["one", "2", "three"])),
        (ak.Array([["one", "two"], [], ["three"]]), "two"),
        (ak.Array(["one", None, "three"]), "one"),
        (ak.Array([b"one", b"two", b"three"]), b"two"),
    ],
)
@pytest.mark.parametrize("ufunc", [np.equal, np.not_equal])
def test_typetracer_matches_numpy(ufunc, array, other, forget_length):
    def to_typetracer(x):
        if not isinstance(x, ak.Array):
            return x
        return ak.Array(x.layout.to_typetracer(forget_length=forget_length))

    expected = ufunc(array, other)
    result = ufunc(to_typetracer(array), to_typetracer(other))

    assert ak.backend(result) == "typetracer"
    assert result.layout.form == expected.layout.form


def test_touches_offsets_and_characters():
    array = ak.Array([{"name": "one", "pt": 1.1}, {"name": "two", "pt": 2.2}])
    form = array.layout.form_with_key("node{id}")
    layout, report = typetracer_with_report(form)

    result = ak.Array(layout).name == "two"

    assert str(result.type) == "## * bool"
    assert set(report.data_touched) == {"node1", "node2"}
