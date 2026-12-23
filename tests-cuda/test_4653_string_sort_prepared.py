# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import gc
import importlib
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")

prepared = importlib.import_module("awkward._connect.cuda._string_sort_prepared")

pytestmark = pytest.mark.thread_unsafe


def buffers(words):
    offsets = cp.asarray([0, *np.cumsum([len(word) for word in words])], dtype=cp.int64)
    return (
        cp.asarray(np.frombuffer(b"".join(words), dtype=np.uint8)),
        offsets[:-1],
        offsets[1:],
        cp.zeros(len(words), dtype=cp.int64),
    )


def test_reuses_factories_with_runtime_arrays_and_lengths(monkeypatch):
    cp.cuda.runtime.deviceSynchronize()
    prepared._setup.cache_clear()
    counts = {"prefix": 0, "sort": 0}
    transform_factory, sort_factory = (
        prepared.make_unary_transform,
        prepared.make_merge_sort,
    )

    def transform(**kwargs):
        counts["prefix"] += 1
        return transform_factory(**kwargs)

    def sort(**kwargs):
        counts["sort"] += 1
        return sort_factory(**kwargs)

    monkeypatch.setattr(prepared, "make_unary_transform", transform)
    monkeypatch.setattr(prepared, "make_merge_sort", sort)
    streams = [cp.cuda.Stream(non_blocking=True), cp.cuda.Stream(non_blocking=True)]
    pending = []
    # Submit before waiting, to check independence of stream-owned scratch.
    for stream in streams:
        with stream:
            for ascending in (True, False):
                for count in (3, 65, 17, 65):
                    words = [b"abcdefgh" + bytes([i % 11]) for i in range(count)]
                    arrays = buffers(words)
                    result = prepared.string_order(*arrays, count, ascending)
                    expected = sorted(
                        range(count), key=words.__getitem__, reverse=not ascending
                    )
                    pending.append((stream, arrays, result, expected))
    for stream, _arrays, result, expected in pending:
        stream.synchronize()
        np.testing.assert_array_equal(cp.asnumpy(result), expected)
    assert counts == {"prefix": 4, "sort": 4}


def test_real_inputs_are_released_after_completion():
    stream = cp.cuda.Stream(non_blocking=True)
    with stream:
        arrays = buffers([b"z", b"a", b"a\x00"])
        refs = [weakref.ref(array) for array in arrays]
        result = prepared.string_order(*arrays, 3, True)
    stream.synchronize()
    np.testing.assert_array_equal(cp.asnumpy(result), [1, 2, 0])
    del arrays
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_per_thread_default_streams_do_not_share_scratch():
    cp.cuda.runtime.deviceSynchronize()
    prepared._setup.cache_clear()
    barrier = Barrier(2)

    def run(seed):
        with cp.cuda.Device(0), cp.cuda.Stream.ptds:
            # Attach this thread's context before rendezvous and cache lookup.
            cp.empty(1)
            barrier.wait(timeout=60)
            pending = []
            for count in (257, 513, 257, 65):
                words = [bytes([97 + (i + seed) % 20]) for i in range(count)]
                values = buffers(words)
                result = prepared.string_order(*values, count, True)
                expected = sorted(range(count), key=words.__getitem__)
                pending.append((values, result, expected))
            cp.cuda.get_current_stream().synchronize()
            for _values, result, expected in pending:
                np.testing.assert_array_equal(cp.asnumpy(result), expected)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, seed) for seed in (0, 7)]
        for future in futures:
            future.result(timeout=180)
    assert prepared._setup.cache_info().currsize == 2
