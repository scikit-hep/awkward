# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak
from awkward._backends.cupy import CupyBackend

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("empty", [False, True])
def test_flatten(dtype, empty):
    with cp.cuda.Stream(non_blocking=True) as stream:
        offsets = [
            cp.asarray([2, 4, 4, 7], dtype=cp.int64),
            cp.asarray([1, 3, 6], dtype=cp.int64),
        ]
        pointers = cp.asarray([x.data.ptr for x in offsets], dtype=cp.intp)
        tags = cp.asarray([] if empty else [1, 0, 1, 0], dtype=cp.int8)
        index = cp.asarray([] if empty else [1, 0, 0, 1], dtype=dtype)
        total = cp.full(2, 99, dtype=cp.int64)
        outtags = cp.full(12, 99, dtype=cp.int8)
        outindex = cp.full(12, 99, dtype=cp.int64)
        outoffsets = cp.full(len(tags) + 2, 99, dtype=cp.int64)
        backend = CupyBackend.instance()
        assert (
            backend[
                "awkward_UnionArray_flatten_length", np.int64, np.int8, dtype, np.int64
            ](total, tags, index, len(tags), pointers)
            is None
        )
        assert (
            backend[
                "awkward_UnionArray_flatten_combine",
                np.int8,
                np.int64,
                np.int64,
                np.int8,
                dtype,
                np.int64,
            ](outtags, outindex, outoffsets, tags, index, len(tags), pointers)
            is None
        )
        stream.synchronize()
    assert total.get().tolist() == [0 if empty else 7, 99]
    assert outtags.get().tolist() == (
        [99] * 12 if empty else [1, 1, 1, 0, 0, 1, 1] + [99] * 5
    )
    assert outindex.get().tolist() == (
        [99] * 12 if empty else [3, 4, 5, 2, 3, 1, 2] + [99] * 5
    )
    assert outoffsets.get().tolist() == ([0, 99] if empty else [0, 3, 5, 7, 7, 99])


@pytest.mark.parametrize(
    "tag_dtype,index_dtype",
    [
        (np.int64, np.int64),
        (np.int8, np.int32),
        (np.int8, np.int64),
        (np.int8, np.uint32),
    ],
)
@pytest.mark.parametrize(
    "starts,counts",
    [
        ([], []),
        ([0, 4, 8], [2, 0, 3]),
        ([5, 0, 2], [3, 4, 2]),
        ([0, 1, 2], [4, 3, 2]),
        ([4, 4, 7], [-2, 0, 2]),
    ],
)
def test_nested(tag_dtype, index_dtype, starts, counts):
    expected_tags = np.full(20, 99, dtype=tag_dtype)
    expected_index = np.full(20, 99, dtype=index_dtype)
    k = 0
    for start, count in zip(starts, counts, strict=False):
        for j in range(start, start + count):
            expected_tags[j], expected_index[j] = 3, k
            k += 1
    with cp.cuda.Stream(non_blocking=True) as stream:
        tags, index = (
            cp.asarray(expected_tags * 0 + 99),
            cp.asarray(expected_index * 0 + 99),
        )
        scratch = cp.asarray([*starts, 99], dtype=cp.int64)
        counts_device = cp.asarray(counts, dtype=cp.int64)
        assert (
            CupyBackend.instance()[
                "awkward_UnionArray_nestedfill_tags_index",
                tag_dtype,
                index_dtype,
                np.int64,
                np.int64,
            ](tags, index, scratch, 3, counts_device, len(starts))
            is None
        )
        stream.synchronize()
    np.testing.assert_array_equal(tags.get(), expected_tags)
    np.testing.assert_array_equal(index.get(), expected_index)
    assert scratch.get().tolist() == [
        x + y for x, y in zip(starts, counts, strict=False)
    ] + [99]


def test_public_flatten():
    source = ak.Array([[1, 2], ["x"], [], [3], ["y", "z"]])
    gpu = ak.to_backend(source, "cuda")
    assert ak.to_list(ak.flatten(gpu)) == ak.to_list(ak.flatten(source))


def test_prepared_flatten_rebinds_buffers():
    from awkward._connect.cuda import _unionarray

    previous = []
    with cp.cuda.Stream(non_blocking=True):
        for offsets in ([2, 4, 4], [1, 2, 5]):
            device_offsets = cp.asarray(offsets, dtype=cp.int64)
            pointers = cp.asarray([device_offsets.data.ptr], dtype=cp.int64)
            tags = cp.asarray([0, 0], dtype=cp.int8)
            index = cp.asarray([1, 0], dtype=cp.int64)
            total = cp.full(2, 99, dtype=cp.int64)
            outtags = cp.full(10, 99, dtype=cp.int8)
            outindex = cp.full(10, 99, dtype=cp.int64)
            outoffsets = cp.full(4, 99, dtype=cp.int64)
            _unionarray.flatten_length(total, tags, index, 2, pointers)
            _unionarray.flatten_combine(
                outtags, outindex, outoffsets, tags, index, 2, pointers
            )
            expected = list(range(offsets[1], offsets[2])) + list(
                range(offsets[0], offsets[1])
            )
            assert total.get().tolist() == [len(expected), 99]
            assert outindex.get().tolist() == expected + [99] * (10 - len(expected))
            assert outoffsets.get().tolist() == [
                0,
                offsets[2] - offsets[1],
                len(expected),
                99,
            ]
            previous.append((outindex, expected + [99] * (10 - len(expected))))
        for output, expected in previous:
            assert output.get().tolist() == expected


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("length", [3, 64, 65, 1024])
def test_prepared_nested_rebinding(length, overlap):
    from awkward._connect.cuda import _unionarray

    retained = []
    with cp.cuda.Stream(non_blocking=True):
        for shift in (0, 1):
            starts = np.arange(length, dtype=np.int64) * (1 if overlap else 4)
            counts = np.full(length, 3 + shift, dtype=np.int64)
            counts[length // 2] = -1
            capacity = int(max(starts + np.maximum(counts, 0))) + 3
            expected_tags = np.full(capacity, 99, dtype=np.int8)
            expected_index = np.full(capacity, 99, dtype=np.int64)
            rank = 0
            for start, count in zip(starts, counts, strict=True):
                for item in range(start, start + count):
                    expected_tags[item], expected_index[item] = 3, rank
                    rank += 1
            tags = cp.full(capacity, 99, dtype=cp.int8)
            index = cp.full(capacity, 99, dtype=cp.int64)
            scratch = cp.asarray(np.append(starts, 99))
            _unionarray.nestedfill_tags_index(
                tags, index, scratch, 3, cp.asarray(counts), length
            )
            np.testing.assert_array_equal(tags.get(), expected_tags)
            np.testing.assert_array_equal(index.get(), expected_index)
            np.testing.assert_array_equal(scratch.get(), np.append(starts + counts, 99))
            retained.append((index, expected_index))
        for index, expected in retained:
            np.testing.assert_array_equal(index.get(), expected)


def test_nested_factory_reuse_across_lengths_and_tags(monkeypatch):
    from awkward._connect.cuda import _unionarray as module

    module._nested_setup.cache_clear()
    builds = []
    for name in ("make_unary_transform", "make_inclusive_scan", "make_reduce_into"):
        original = getattr(module, name)

        def track(*args, _original=original, _name=name, **kwargs):
            builds.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, track)
    with cp.cuda.Stream(non_blocking=True) as stream:
        # Warm both bounded and parallel paths, then vary every scalar/shape.
        for iteration, length in enumerate((3, 65, 4, 66, 100, 64, 101, 3)):
            tag = iteration % 3
            starts = cp.arange(length + 2, dtype=cp.int64) * 2
            counts = cp.full(length + 2, 2, dtype=cp.int64)
            tags = cp.full(2 * length + 3, 99, dtype=cp.int8)
            index = cp.full(2 * length + 3, 99, dtype=cp.int64)
            module.nestedfill_tags_index(tags, index, starts, tag, counts, length)
            stream.synchronize()
            np.testing.assert_array_equal(tags[: 2 * length].get(), tag)
            np.testing.assert_array_equal(
                index[: 2 * length].get(), np.arange(2 * length)
            )
            np.testing.assert_array_equal(tags[2 * length :].get(), 99)
            np.testing.assert_array_equal(
                starts[length:].get(), np.arange(length, length + 2) * 2
            )
            if iteration == 1:
                warmed = list(builds)
            elif iteration > 1:
                assert builds == warmed
    assert module._nested_setup.cache_info().misses == 1


@pytest.mark.parametrize("kind", ["nested", "flatten", "combine"])
def test_prepared_scratch_released_without_another_call(kind):
    import gc

    from awkward._connect.cuda import _unionarray as module

    def invoke(length):
        if kind == "nested":
            starts = cp.arange(length, dtype=cp.int64) * 2
            counts = cp.full(length, 2, dtype=cp.int64)
            tags = cp.empty(2 * length, dtype=cp.int8)
            index = cp.empty(2 * length, dtype=cp.int64)
            module.nestedfill_tags_index(tags, index, starts, 2, counts, length)
        else:
            offsets = cp.arange(length + 1, dtype=cp.int64)
            pointers = cp.asarray([offsets.data.ptr], dtype=cp.int64)
            tags = cp.zeros(length, dtype=cp.int8)
            index = cp.arange(length, dtype=cp.int64)
            if kind == "flatten":
                total = cp.empty(1, dtype=cp.int64)
                module.flatten_length(total, tags, index, length, pointers)
            else:
                outtags = cp.empty(length, dtype=cp.int8)
                outindex = cp.empty(length, dtype=cp.int64)
                outoffsets = cp.empty(length + 1, dtype=cp.int64)
                module.flatten_combine(
                    outtags, outindex, outoffsets, tags, index, length, pointers
                )
            # Keep pointees alive until the queued pointer-table load completes.
        cp.cuda.get_current_stream().synchronize()

    with cp.cuda.Stream(non_blocking=True):
        invoke(128)
        gc.collect()
        pool = cp.get_default_memory_pool()
        before = pool.used_bytes()
        invoke(131072)
        gc.collect()
        # Permit the explicitly bounded workspace cache, never row-sized arenas.
        # No cache clear or subsequent kernel call may release the buffers.
        assert pool.used_bytes() <= before + 1024 * 1024 + 8192
