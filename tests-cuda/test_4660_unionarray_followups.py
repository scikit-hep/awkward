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
