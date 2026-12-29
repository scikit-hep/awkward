# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from collections import UserDict

import awkward as ak
from awkward._layout import merge_mappings


def test_empty_single_and_shared_mappings_keep_identity():
    default = {"fallback": 1}
    assert merge_mappings([], default) is default
    mapping = UserDict({"x": 1})
    assert merge_mappings([mapping]) is mapping
    assert merge_mappings([mapping, mapping, mapping]) is mapping


def test_distinct_mappings_merge_in_order():
    first = {"x": 1, "shared": "first"}
    second = {"y": 2, "shared": "second"}
    actual = merge_mappings([first, second])
    assert actual == {"x": 1, "shared": "second", "y": 2}
    assert list(actual) == ["x", "shared", "y"]
    assert first == {"x": 1, "shared": "first"}
    assert second == {"y": 2, "shared": "second"}


def test_removing_named_axes_preserves_other_attributes():
    original = ak.with_named_axis(
        ak.Array([[1, 2], [3]], attrs={"label": "events"}), ("row", "value")
    )
    actual = ak.without_named_axis(original)
    assert actual.to_list() == [[1, 2], [3]]
    assert actual.attrs == {"label": "events"}
    assert original.named_axis == {"row": 0, "value": 1}


def test_equal_distinct_mappings_still_produce_a_merge():
    first = {"x": 1}
    second = {"x": 1}
    merged = merge_mappings([first, second])
    assert merged == first
    assert merged is not first
    assert merged is not second
