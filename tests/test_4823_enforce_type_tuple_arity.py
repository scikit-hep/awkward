# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pytest

import awkward as ak


def test_tuple_different_arity():
    # Growing and shrinking tuples inside a list (_type_is_enforceable)
    nested_one = ak.Array([[(1,), (2,)]])
    grown = ak.enforce_type(nested_one, "var * (int64, ?float64)")
    assert grown.type == ak.types.ArrayType(
        ak.types.from_datashape("var * (int64, ?float64)", highlevel=False), 1
    )
    assert grown.to_list() == [[(1, None), (2, None)]]

    nested_two = ak.Array([[(1, 2.0), (3, 4.0)]])
    shrunk = ak.enforce_type(nested_two, "var * (int64)")
    assert shrunk.type == ak.types.ArrayType(
        ak.types.from_datashape("var * (int64)", highlevel=False), 1
    )
    assert shrunk.to_list() == [[(1,), (3,)]]

    # Growing and shrinking tuples inside an option (_type_is_enforceable)
    opt_one = ak.Array([(1,), None])
    opt_grown = ak.enforce_type(opt_one, "?(int64, ?float64)")
    assert opt_grown.type == ak.types.ArrayType(
        ak.types.from_datashape("?(int64, ?float64)", highlevel=False), 2
    )
    assert opt_grown.to_list() == [(1, None), None]

    opt_two = ak.Array([(1, 2.0), None])
    opt_shrunk = ak.enforce_type(opt_two, "?(int64)")
    assert opt_shrunk.type == ak.types.ArrayType(
        ak.types.from_datashape("?(int64)", highlevel=False), 2
    )
    assert opt_shrunk.to_list() == [(1,), None]

    # Union of tuples with different arities -> single tuple (_type_is_enforceable)
    union_tuples = ak.Array([(1,), (2, 3.0)])
    merged = ak.enforce_type(union_tuples, "(int64, ?float64)")
    assert merged.type == ak.types.ArrayType(
        ak.types.from_datashape("(int64, ?float64)", highlevel=False), 2
    )
    assert merged.to_list() == [(1, None), (2, 3.0)]

    # Non-optional added slot in union of tuples falls back to projection check
    with pytest.raises(ValueError, match=r"equivalent to their projections"):
        ak.enforce_type(union_tuples, "(int64, float64)")

    # Tuple -> union of tuples with different arities (_layout_has_type)
    one_tuple = ak.Array([(1,)])
    in_union_longer_first = ak.enforce_type(
        one_tuple, "union[(int64, float64), (int64)]"
    )
    assert in_union_longer_first.type == ak.types.ArrayType(
        ak.types.from_datashape("union[(int64), (int64, float64)]", highlevel=False), 1
    )
    assert in_union_longer_first.to_list() == [(1,)]

    two_tuple = ak.Array([(1, 2.0)])
    in_union_shorter_first = ak.enforce_type(
        two_tuple, "union[(int64), (int64, float64)]"
    )
    assert in_union_shorter_first.type == ak.types.ArrayType(
        ak.types.from_datashape("union[(int64, float64), (int64)]", highlevel=False), 1
    )
    assert in_union_shorter_first.to_list() == [(1, 2.0)]

    # Typetracer parity
    tt_nested = ak.Array(nested_one.layout.to_typetracer())
    tt_grown = ak.enforce_type(tt_nested, "var * (int64, ?float64)")
    assert tt_grown.type == grown.type
