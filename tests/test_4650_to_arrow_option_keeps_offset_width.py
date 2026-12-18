# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import numpy as np
import pytest

import awkward as ak

pytest.importorskip("pyarrow")

INDEX_TYPES = [ak.index.Index32, ak.index.IndexU32, ak.index.Index64]
KINDS = ["list", "string", "bytestring"]


def make_content(index_type, kind):
    offsets = index_type(np.array([0, 2], np.int64))
    if kind == "list":
        content = ak.contents.NumpyArray(np.array([1, 2]))
        parameters = {}
    elif kind == "string":
        content = ak.contents.NumpyArray(
            np.array([104, 105], np.uint8), parameters={"__array__": "char"}
        )
        parameters = {"__array__": "string"}
    else:
        content = ak.contents.NumpyArray(
            np.array([104, 105], np.uint8), parameters={"__array__": "byte"}
        )
        parameters = {"__array__": "bytestring"}
    return ak.contents.ListOffsetArray(offsets, content, parameters=parameters)


def to_arrow_option(content, **options):
    option = ak.contents.IndexedOptionArray(ak.index.Index64(np.array([0])), content)
    return ak.to_arrow(ak.Array(option), **options)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("index_type", INDEX_TYPES)
@pytest.mark.parametrize("to32", [False, True])
def test_indexed_option_keeps_offset_width(kind, index_type, to32):
    # An IndexedOptionArray is converted through a ListArray carry, which must not
    # widen the offsets: the Arrow type follows the width of the original layout.
    content = make_content(index_type, kind)
    plain = ak.to_arrow(
        ak.Array(content), list_to32=to32, string_to32=to32, bytestring_to32=to32
    )
    option = to_arrow_option(
        content, list_to32=to32, string_to32=to32, bytestring_to32=to32
    )

    assert option.type.storage_type == plain.type.storage_type


def test_option_record_field_matches_plain_field():
    # `ak.to_arrow_table` reaches the IndexedOptionArray path for a field of an
    # option-type record; it must not change the field's Arrow type.
    bytestring = make_content(ak.index.Index32, "bytestring")
    inner = ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([1], np.int8)), bytestring, valid_when=True
    )
    nested = ak.Array(ak.contents.UnmaskedArray(ak.contents.RecordArray([inner], [""])))
    flat = ak.Array(inner)

    nested_type = ak.to_arrow_table(nested).schema.field(0).type
    flat_type = ak.to_arrow_table(flat).schema.field(0).type

    assert nested_type.storage_type == flat_type.storage_type


@pytest.mark.parametrize("kind", KINDS)
def test_64_bit_offsets_stay_large(kind):
    content = make_content(ak.index.Index64, kind)
    plain = ak.to_arrow(ak.Array(content))
    option = to_arrow_option(content)

    assert str(plain.type.storage_type).startswith("large_")
    assert option.type.storage_type == plain.type.storage_type


def test_non_contiguous_list_array_keeps_32_bit_offsets():
    # Compacting non-contiguous starts/stops must not force 64-bit offsets either.
    content = ak.contents.NumpyArray(np.array([1, 2, 3, 4]))
    layout = ak.contents.ListArray(
        ak.index.Index32(np.array([2, 0], np.int32)),
        ak.index.Index32(np.array([4, 2], np.int32)),
        content,
    )
    contiguous = ak.contents.ListOffsetArray(
        ak.index.Index32(np.array([0, 2, 4], np.int32)), content
    )

    assert (
        ak.to_arrow(ak.Array(layout)).type.storage_type
        == ak.to_arrow(ak.Array(contiguous)).type.storage_type
    )


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("index_type", INDEX_TYPES)
@pytest.mark.parametrize("to32", [False, True])
def test_bytemasked_non_empty_null_keeps_offset_width(kind, index_type, to32):
    # Masking out a non-empty list in ListOffsetArray._to_arrow compacts through
    # ListArray; it must still preserve the original offset width.
    content = make_content(index_type, kind)
    options = {"list_to32": to32, "string_to32": to32, "bytestring_to32": to32}
    plain = ak.to_arrow(ak.Array(content), **options)
    masked = ak.to_arrow(
        ak.Array(
            ak.contents.ByteMaskedArray(
                ak.index.Index8(np.array([0], np.int8)), content, valid_when=True
            )
        ),
        **options,
    )

    assert masked.type.storage_type == plain.type.storage_type
    assert masked.to_pylist() == [None]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("index_type", INDEX_TYPES)
def test_indexed_option_with_null_keeps_offset_width(kind, index_type):
    content = make_content(index_type, kind)
    plain = ak.to_arrow(ak.Array(content))
    option = ak.to_arrow(
        ak.Array(
            ak.contents.IndexedOptionArray(ak.index.Index64(np.array([-1, 0])), content)
        )
    )

    assert option.type.storage_type == plain.type.storage_type
    assert option.to_pylist() == [None, plain.to_pylist()[0]]


BIG = 3_000_000_000


def test_uint32_list_array_narrows_by_span():
    # Contiguous uint32 starts/stops keep their (large) absolute values through
    # `to_ListOffsetArray64`; the width must follow the span, as it does for
    # the equivalent `ListOffsetArray`. Field-less records avoid a real buffer.
    content = ak.contents.RecordArray([], None, length=BIG + 2)
    list_array = ak.contents.ListArray(
        ak.index.IndexU32(np.array([BIG], np.uint32)),
        ak.index.IndexU32(np.array([BIG + 2], np.uint32)),
        content,
    )
    list_offset_array = ak.contents.ListOffsetArray(
        ak.index.IndexU32(np.array([BIG, BIG + 2], np.uint32)), content
    )

    result = ak.to_arrow(ak.Array(list_array))
    expected = ak.to_arrow(ak.Array(list_offset_array))
    assert result.type.storage_type == expected.type.storage_type
    assert result.to_pylist() == [[(), ()]]


def test_uint32_list_array_ignores_entries_past_length():
    # A ByteMaskedArray's content may be longer than its mask; entries past the
    # mask are not converted and must not force 64-bit offsets.
    content = ak.contents.RecordArray([], None, length=BIG)
    list_array = ak.contents.ListArray(
        ak.index.IndexU32(np.array([0, 2], np.uint32)),
        ak.index.IndexU32(np.array([2, BIG], np.uint32)),
        content,
    )
    masked = ak.contents.ByteMaskedArray(
        ak.index.Index8(np.array([1], np.int8)), list_array, valid_when=True
    )

    result = ak.to_arrow(ak.Array(masked))
    assert str(result.type.storage_type).startswith("list<")
    assert result.to_pylist() == [[(), ()]]
