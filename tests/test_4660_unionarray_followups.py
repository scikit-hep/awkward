# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

from tests.test_4486_unionarray_compute import kernels


@pytest.mark.parametrize("padding", [0, 5])
def test_flatten_reuses_setup_across_more_than_cache_capacity(padding):
    module, pointers = kernels()
    pointers[123] = np.array([4, 1, 1, 5], dtype=np.int64)
    table = np.array([123], dtype=np.int64)
    # Negative, zero and positive differences require distinct signed and
    # positive prefix sums. Spare input capacity must not affect either sum.
    for length in (*range(1, 43), 3, 42):
        index = np.arange(length + 2, dtype=np.int64) % 3
        tags = np.zeros(length + 2, dtype=np.int8)
        sizes = np.diff(pointers[123])[index[:length]]
        expected = [
            item
            for row in index[:length]
            for item in range(*pointers[123][row : row + 2])
        ]
        capacity = len(expected) + padding
        outtags = np.full(capacity, 99, dtype=np.int8)
        outindex = np.full(capacity, 99, dtype=np.int64)
        outoffsets = np.full(length + 3, 99, dtype=np.int64)
        module.flatten_combine(
            outtags, outindex, outoffsets, tags, index, length, table
        )
        np.testing.assert_array_equal(outindex, expected + [99] * padding)
        np.testing.assert_array_equal(outtags, [0] * len(expected) + [99] * padding)
        np.testing.assert_array_equal(outoffsets, np.r_[0, sizes.cumsum(), 99, 99])
    assert module._flatten_setup.cache_info().misses == 1
    setup = module._flatten_setup(
        0, 1, 123, tags.dtype.str, index.dtype.str, outtags.dtype.str, True
    )
    assert len(setup.algorithms) == 1  # one pair scan, not two scalar scans
    assert len(setup.algorithms["prefixes"][1]) == 32
    assert setup.workspace.size == 16


@pytest.mark.parametrize("length", [1, 3, 64, 65, 129])
def test_nested_random_overlaps_and_empty_rows(length):
    module, _ = kernels()
    rng = np.random.default_rng(4486 + length)
    for _ in range(15):
        starts = rng.integers(0, 70, length, dtype=np.int64)
        counts = rng.integers(-3, 20, length, dtype=np.int64)
        tags = np.full(100, 99, dtype=np.int8)
        index = np.full(100, 99, dtype=np.int64)
        expected = index.copy()
        expected_tags = tags.copy()
        rank = 0
        for start, count in zip(starts, counts, strict=True):
            for item in range(start, start + count):
                expected[item] = rank
                expected_tags[item] = 2
                rank += 1
        scratch = np.r_[starts, 999]
        module.nestedfill_tags_index(tags, index, scratch, 2, counts, length)
        np.testing.assert_array_equal(index, expected)
        np.testing.assert_array_equal(tags, expected_tags)
        np.testing.assert_array_equal(scratch, np.r_[starts + counts, 999])


def test_workspace_reuse_is_bounded_and_stream_specific():
    module, pointers = kernels()
    pointers[123] = np.array([0, 1], dtype=np.int64)
    tags = np.zeros(1, dtype=np.int8)
    index = np.zeros(1, dtype=np.int64)
    table = np.array([123], dtype=np.int64)
    total = np.empty(1, dtype=np.int64)

    def invoke():
        module.flatten_length(total, tags, index, 1, table)

    invoke()
    setup = module._flatten_setup(
        0, 1, 123, tags.dtype.str, index.dtype.str, total.dtype.str, False
    )
    workspace = setup.workspace
    invoke()
    assert setup.workspace is workspace
    setup.algorithms["total"][1][1] = 2 * 1024 * 1024
    invoke()
    assert setup.workspace is workspace  # oversized workspace is not cached
    other = module._flatten_setup(
        0, 1, 456, tags.dtype.str, index.dtype.str, total.dtype.str, False
    )
    assert other is not setup
    assert other.workspace is None


def test_nested_empty_output_still_advances_starts():
    module, _ = kernels()
    starts = np.array([2, 5, 0], dtype=np.int64)
    counts = np.array([-2, 0, 0], dtype=np.int64)
    module.nestedfill_tags_index(
        np.empty(0, dtype=np.int8),
        np.empty(0, dtype=np.int64),
        starts,
        2,
        counts,
        3,
    )
    np.testing.assert_array_equal(starts, [0, 5, 0])
