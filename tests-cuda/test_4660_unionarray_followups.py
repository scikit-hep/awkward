# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")


@pytest.mark.parametrize("step", [1, 2])
def test_structured_binding_avoids_dtype_description(step, monkeypatch):
    try:
        from numpy._core import _internal
    except ImportError:
        from numpy.core import _internal

    from awkward._connect.cuda import _unionarray as module

    state = module._ArrayState(module._Prefixes.dtype)
    descriptor = state.__cuda_array_interface__["descr"]
    arrays = [cp.empty(length, dtype=state.dtype)[::step] for length in (3, 65, 0)]
    expected = [array.__cuda_array_interface__ for array in arrays]

    def describe(*args, **kwargs):
        pytest.fail("binding rebuilt the structured dtype description")

    with monkeypatch.context() as patch:
        patch.setattr(_internal, "_array_descr", describe)
        for array, interface in zip(arrays, expected, strict=True):
            state.bind(array)
            actual = state.__cuda_array_interface__
            for key in ("shape", "strides", "typestr", "data"):
                assert actual[key] == interface[key]
            assert actual["descr"] is descriptor
            state.clear()
            assert state.data_ptr() == 0 and len(state) == 0


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
def test_flatten_pair_scan_varying_lengths_and_streams(dtype, monkeypatch):
    from awkward._connect.cuda import _unionarray as module

    module._flatten_setup.cache_clear()
    builds = []
    for name in ("make_unary_transform", "make_inclusive_scan", "make_reduce_into"):
        original = getattr(module, name)

        def track(*args, _original=original, _name=name, **kwargs):
            builds.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, name, track)
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
    retained = []
    for length in range(1, 43):
        for stream in streams:
            with stream:
                # Change pointee values as well as addresses and lengths;
                # stale prepared iterator state must not pass by coincidence.
                host_offsets = np.array([4, 1, 1, 5]) + length
                offsets = cp.asarray(host_offsets, dtype=cp.int64)
                pointers = cp.asarray([offsets.data.ptr], dtype=cp.int64)
                index = cp.arange(length + 2, dtype=dtype) % 3
                tags = cp.zeros(length + 2, dtype=cp.int8)
                rows = np.arange(length) % 3
                expected = [
                    item for row in rows for item in range(*host_offsets[row : row + 2])
                ]
                outtags = cp.full(len(expected) + 3, 99, dtype=cp.int8)
                outindex = cp.full(len(expected) + 3, 99, dtype=cp.int64)
                outoffsets = cp.full(length + 3, 99, dtype=cp.int64)
                module.flatten_combine(
                    outtags, outindex, outoffsets, tags, index, length, pointers
                )
                # Keep pointer-table pointees and inputs alive across both
                # streams; compare after submission, not between launches.
                retained.append(
                    (
                        offsets,
                        pointers,
                        tags,
                        index,
                        outtags,
                        outindex,
                        outoffsets,
                        expected,
                        rows,
                    )
                )
        if length == 1:
            warmed = list(builds)
        else:
            assert builds == warmed
    for stream in streams:
        stream.synchronize()
    for _, _, _, _, tags, index, offsets, expected, rows in retained:
        np.testing.assert_array_equal(index.get(), expected + [99] * 3)
        np.testing.assert_array_equal(tags.get(), [0] * len(expected) + [99] * 3)
        np.testing.assert_array_equal(
            offsets.get(), np.r_[0, np.array([-3, 0, 4])[rows].cumsum(), 99, 99]
        )
    assert module._flatten_setup.cache_info().misses == 2
    for stream in streams:
        with stream:
            setup = module._flatten_setup(
                cp.cuda.runtime.getDevice(),
                cp.cuda.driver.ctxGetCurrent(),
                stream.ptr,
                np.dtype(np.int8).str,
                np.dtype(dtype).str,
                np.dtype(np.int8).str,
                True,
            )
        assert setup.sizes.dtype.names == ("signed", "positive")
        _, _, scan_states = setup.algorithms["prefixes"]
        states = [*setup.states, *scan_states.values()]
        states.extend(
            state for _, _, state in setup.transforms.values() if state is not None
        )
        for state in states:
            assert state.__cuda_array_interface__["data"] == (0, False)
            assert state.__cuda_array_interface__["shape"] == (0,)


@pytest.mark.parametrize("length", [3, 64, 65, 129])
def test_nested_random_last_writer_wins(length):
    from awkward._connect.cuda import _unionarray as module

    rng = np.random.default_rng(4486 + length)
    starts = rng.integers(0, 70, length, dtype=np.int64)
    counts = rng.integers(-3, 20, length, dtype=np.int64)
    expected = np.full(100, 99, dtype=np.int64)
    expected_tags = np.full(100, 99, dtype=np.int8)
    rank = 0
    for start, count in zip(starts, counts, strict=True):
        for item in range(start, start + count):
            expected[item], expected_tags[item] = rank, 2
            rank += 1
    with cp.cuda.Stream(non_blocking=True) as stream:
        tags = cp.full(100, 99, dtype=cp.int8)
        index = cp.full(100, 99, dtype=cp.int64)
        scratch = cp.asarray(np.r_[starts, 999])
        device_counts = cp.asarray(counts)
        module.nestedfill_tags_index(tags, index, scratch, 2, device_counts, length)
        stream.synchronize()
    np.testing.assert_array_equal(index.get(), expected)
    np.testing.assert_array_equal(tags.get(), expected_tags)
    np.testing.assert_array_equal(scratch.get(), np.r_[starts + counts, 999])


@pytest.mark.parametrize("kind", ["length", "combine", "nested"])
def test_multithreaded_ptds_workspace_ownership(kind, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, current_thread

    from awkward._connect.cuda import _unionarray as module

    device = cp.cuda.runtime.getDevice()
    cache = module._nested_setup if kind == "nested" else module._flatten_setup
    setup_type = module._NestedFill if kind == "nested" else module._Flatten
    original = setup_type.run
    records = {}
    contexts = {}

    def run(self, *args, **kwargs):
        # Observe the actual setup selected by the public wrapper, rather than
        # constructing a separate test cache key that could hide a routing bug.
        records.setdefault(current_thread(), []).append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(setup_type, "run", run)
    cache.cache_clear()
    barrier = Barrier(2, timeout=180)

    def worker(owner):
        with cp.cuda.Device(device), cp.cuda.Stream.ptds as stream:
            assert cp.cuda.get_current_stream().ptr == 2
            fixtures = []
            for iteration, length in enumerate((64, 4096, 16384, 129, 8192)):
                if kind == "nested":
                    starts = np.arange(length, dtype=np.int64) * 3
                    counts = np.full(length, owner + 1, dtype=np.int64)
                    counts[::7] = 0
                    expected_index = np.full(3 * length + 3, 99, dtype=np.int64)
                    expected_tags = np.full(3 * length + 3, 99, dtype=np.int8)
                    tag = owner * 10 + iteration + 1
                    rank = 0
                    for start, count in zip(starts, counts, strict=True):
                        expected_index[start : start + count] = np.arange(
                            rank, rank + count
                        )
                        expected_tags[start : start + count] = tag
                        rank += count
                    output = cp.full(expected_index.size, 99, dtype=cp.int64)
                    tags = cp.full(expected_tags.size, 99, dtype=cp.int8)
                    scratch = cp.asarray(np.r_[starts, 999, 999])
                    device_counts = cp.asarray(np.r_[counts, 9, 9])
                    args = (tags, output, scratch, tag, device_counts, length)
                    expected = (
                        (tags, expected_tags),
                        (output, expected_index),
                        (scratch, np.r_[starts + counts, 999, 999]),
                    )
                    keepalive = ()
                else:
                    host_offsets = np.array([4, 1, 1, 5]) + 100 * owner + iteration
                    offsets = cp.asarray(host_offsets, dtype=cp.int64)
                    table = cp.asarray([offsets.data.ptr], dtype=cp.int64)
                    rows = np.arange(length, dtype=np.int64) % 3
                    index = cp.asarray(np.r_[rows, 0, 0])
                    tags = cp.zeros(length + 2, dtype=cp.int8)
                    signed = np.r_[0, np.diff(host_offsets)[rows].cumsum()]
                    if kind == "length":
                        output = cp.full(3, 99, dtype=cp.int64)
                        args = (output, tags, index, length, table)
                        expected = ((output, [signed[-1], 99, 99]),)
                    else:
                        carry = np.concatenate(
                            [np.arange(*host_offsets[row : row + 2]) for row in rows]
                        )
                        output = cp.full(carry.size + 3, 99, dtype=cp.int64)
                        outtags = cp.full(carry.size + 3, 99, dtype=cp.int8)
                        outoffsets = cp.full(length + 3, 99, dtype=cp.int64)
                        args = (outtags, output, outoffsets, tags, index, length, table)
                        expected = (
                            (output, np.r_[carry, 99, 99, 99]),
                            (outtags, np.r_[np.zeros(carry.size), 99, 99, 99]),
                            (outoffsets, np.r_[signed, 99, 99]),
                        )
                    # The pointer table does not own its pointee. Retain every
                    # invocation's inputs and outputs until this PTDS completes.
                    keepalive = (offsets,)
                fixtures.append((args, expected, keepalive))
            function = {
                "length": module.flatten_length,
                "combine": module.flatten_combine,
                "nested": module.nestedfill_tags_index,
            }[kind]
            contexts[current_thread()] = cp.cuda.driver.ctxGetCurrent()
            try:
                # Allocate/upload all fixtures and warm each thread's setup
                # before concurrent submissions. No result get fences the loop.
                function(*fixtures[0][0])
                stream.synchronize()
                barrier.wait()
                for args, _, _ in fixtures[1:]:
                    function(*args)
                    barrier.wait()
                stream.synchronize()
                for _, expected, _ in fixtures:
                    for actual, reference in expected:
                        np.testing.assert_array_equal(actual.get(), reference)
            except BaseException:
                barrier.abort()  # do not leave the peer waiting after a failure
                raise
            finally:
                stream.synchronize()

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(worker, owner) for owner in range(2)]
            for future in futures:
                future.result()
        assert len(records) == 2
        # Context separation must not accidentally make the old stream-only
        # key pass: both workers use the same device's primary CUDA context.
        assert len(set(contexts.values())) == 1
        setups = []
        for calls in records.values():
            assert len(calls) == 5 and all(setup is calls[0] for setup in calls)
            setups.append(calls[0])
        assert setups[0] is not setups[1]
        assert setups[0].workspace is not None and setups[1].workspace is not None
        assert setups[0].workspace.data.ptr != setups[1].workspace.data.ptr
        if kind == "nested":
            assert setups[0].parameter.data.ptr != setups[1].parameter.data.ptr
        assert cache.cache_info().misses == 2
    finally:
        cache.cache_clear()
