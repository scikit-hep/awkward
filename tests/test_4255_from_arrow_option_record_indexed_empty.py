# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

pyarrow = pytest.importorskip("pyarrow")


@pytest.mark.parametrize(
    "wrap_option",
    [
        lambda inner: ak.contents.ByteMaskedArray(
            ak.index.Index8(np.array([], dtype=np.int8)),
            inner,
            valid_when=False,
        ),
        lambda inner: ak.contents.IndexedOptionArray(
            ak.index.Index32(np.array([], dtype=np.int32)),
            inner,
        ),
    ],
)
@pytest.mark.parametrize("fields", [None, ["x"]])
def test_from_arrow_option_record_with_indexed_empty_field(wrap_option, fields):
    inner = ak.contents.RecordArray(
        [
            ak.contents.IndexedArray(
                ak.index.Index32(np.array([], dtype=np.int32)),
                ak.contents.EmptyArray(),
            )
        ],
        fields,
        length=0,
    )
    array = ak.Array(wrap_option(inner))

    pa_array = ak.to_arrow(array)
    roundtripped = ak.from_arrow(pa_array)
    assert roundtripped.type == array.type
    assert roundtripped.to_list() == []

    # ChunkedArray with empty chunks goes through form_popbuffers
    chunked_roundtripped = ak.from_arrow(pyarrow.chunked_array([pa_array]))
    assert chunked_roundtripped.type == array.type
    assert chunked_roundtripped.to_list() == []

    # Without extensionarray metadata
    pa_plain = ak.to_arrow(array, extensionarray=False)
    plain_roundtripped = ak.from_arrow(pa_plain)
    assert plain_roundtripped.to_list() == []


def test_from_arrow_nonnullable_option_metadata_null_struct_field_nonempty():
    struct_type = pyarrow.struct(
        [
            pyarrow.field(
                "x",
                pyarrow.null(),
                nullable=True,
                metadata={b"option_type": b"False"},
            )
        ]
    )
    pa_array = pyarrow.array([{"x": None}, {"x": None}], type=struct_type)

    result = ak.from_arrow(pa_array)
    assert result.to_list() == [{"x": None}, {"x": None}]
