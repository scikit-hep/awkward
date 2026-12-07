# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

pyarrow = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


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

    # Matches the existing normalization for a direct EmptyArray field under an option record
    direct_empty = ak.Array(
        wrap_option(
            ak.contents.RecordArray([ak.contents.EmptyArray()], fields, length=0)
        )
    )
    expected_type = ak.from_arrow(ak.to_arrow(direct_empty)).type

    pa_array = ak.to_arrow(array)
    roundtripped = ak.from_arrow(pa_array)
    assert roundtripped.type == expected_type
    assert roundtripped.to_list() == []

    # Roundtrip reaches a fixed point
    pa_second = ak.to_arrow(roundtripped)
    assert ak.to_arrow(ak.from_arrow(pa_second)).equals(pa_second)

    # ChunkedArray with empty chunks goes through form_popbuffers
    chunked_roundtripped = ak.from_arrow(pyarrow.chunked_array([pa_array]))
    assert chunked_roundtripped.type == expected_type
    assert chunked_roundtripped.to_list() == []

    # Without extensionarray metadata
    pa_plain = ak.to_arrow(array, extensionarray=False)
    plain_roundtripped = ak.from_arrow(pa_plain)
    plain_expected_type = ak.from_arrow(
        ak.to_arrow(direct_empty, extensionarray=False)
    ).type
    assert plain_roundtripped.type == plain_expected_type
    assert plain_roundtripped.to_list() == []


def test_from_arrow_nonnullable_option_metadata_null_struct_field_consistency(tmp_path):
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
    pa_empty = pyarrow.array([], type=struct_type)
    pa_nonempty = pyarrow.array([{"x": None}, {"x": None}], type=struct_type)

    res_empty = ak.from_arrow(pa_empty)
    res_nonempty = ak.from_arrow(pa_nonempty)
    assert res_empty.to_list() == []
    assert res_nonempty.to_list() == [{"x": None}, {"x": None}]
    assert res_empty.type.content == res_nonempty.type.content
    assert str(res_empty.type) == "0 * {x: ?unknown}"
    assert str(res_nonempty.type) == "2 * {x: ?unknown}"

    table = pyarrow.table({"s": pa_nonempty})
    parquet_path = tmp_path / "null_struct.parquet"
    pq.write_table(table, parquet_path)

    meta = ak.metadata_from_parquet(parquet_path)
    from_pq = ak.from_parquet(parquet_path)
    assert meta["form"].type == from_pq.layout.form.type
    assert str(from_pq.type) == "2 * {s: ?{x: ?unknown}}"
