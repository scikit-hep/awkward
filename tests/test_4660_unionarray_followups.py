# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import sys

import numpy as np
import pytest

from tests.test_4486_unionarray_compute import kernels


def test_pair_scan_rebinds_inputs_and_reuses_preparation():
    import gc
    import weakref

    module, pointers = kernels()
    namespace = module._Flatten.run.__globals__
    original = namespace["make_inclusive_scan"]
    factory_calls, observed, references = [], [], []

    def factory(**build):
        factory_calls.append(build)
        prepared = original(**build)

        def call(*, temp_storage, **arguments):
            if temp_storage is not None:
                source = arguments["d_in"].array
                assert source.dtype.names == ("signed", "positive")
                references.append(weakref.ref(source))
                observed.append(
                    (source.copy(), arguments["op"], arguments["init_value"])
                )
            return prepared(temp_storage=temp_storage, **arguments)

        return call

    namespace["make_inclusive_scan"] = factory
    pointers[123] = np.array([4, 1, 1, 5], dtype=np.int64)
    first_op = first_initial = None
    for iteration, length in enumerate((3, 65, 1, 129, 4, 65)):
        # Keep input identities, addresses, values and declared lengths changing.
        pointers[123] = pointers[123] + iteration
        tags = np.zeros(length + 2, dtype=np.int8)
        index = (np.arange(length + 2, dtype=np.int64) + iteration) % 3
        values = np.diff(pointers[123])[index[:length]]
        expected = [
            item
            for row in index[:length]
            for item in range(*pointers[123][row : row + 2])
        ]
        outtags = np.full(len(expected) + 3, 99, dtype=np.int8)
        outindex = np.full(len(expected) + 3, 99, dtype=np.int64)
        offsets = np.full(length + 3, 99, dtype=np.int64)
        module.flatten_combine(
            outtags,
            outindex,
            offsets,
            tags,
            index,
            length,
            np.array([123], dtype=np.int64),
        )
        np.testing.assert_array_equal(outindex, expected + [99] * 3)
        np.testing.assert_array_equal(outtags, [0] * len(expected) + [99] * 3)
        np.testing.assert_array_equal(offsets, np.r_[0, values.cumsum(), 99, 99])
        pair, operation, initial = observed[-1]
        np.testing.assert_array_equal(pair["signed"], values)
        np.testing.assert_array_equal(pair["positive"], np.maximum(values, 0))
        if iteration == 0:
            first_op, first_initial = operation, initial
        assert operation is first_op
        assert initial is first_initial
    assert len(factory_calls) == 1
    gc.collect()
    assert all(reference() is None for reference in references)
    for build in factory_calls:
        assert build["d_in"].array is None
        assert build["d_out"].array is None


@pytest.mark.parametrize("stage", ["bind", "transform", "scan"])
def test_failed_preparation_clears_all_bindings_and_retries(stage):
    module, pointers = kernels()
    pointers[123] = np.array([4, 1, 1, 5], dtype=np.int64)
    tags = np.zeros(3, dtype=np.int8)
    index = np.arange(3, dtype=np.int64)
    table = np.array([123], dtype=np.int64)

    def invoke():
        output = np.full(7, 99, dtype=np.int64)
        offsets = np.full(6, 99, dtype=np.int64)
        module.flatten_combine(
            np.full(7, 99, dtype=np.int8), output, offsets, tags, index, 3, table
        )
        return output, offsets

    invoke()
    setup = module._flatten_setup(
        0, 1, 123, tags.dtype.str, index.dtype.str, tags.dtype.str, True
    )

    def fail(*args, **kwargs):
        raise RuntimeError("preparation failed")

    with pytest.MonkeyPatch.context() as patch:
        if stage == "bind":
            target = setup.algorithms["prefixes"][2]["d_out"]
            original = module._ArrayState.bind

            def bind(self, array):
                original(self, array)
                if self is target:
                    fail()

            patch.setattr(module._ArrayState, "bind", bind)
        elif stage == "transform":
            adapter, _, state = setup.transforms["sizes"]
            patch.setitem(setup.transforms, "sizes", (adapter, fail, state))
        else:
            _, sizes, states = setup.algorithms["prefixes"]
            patch.setitem(setup.algorithms, "prefixes", (fail, sizes, states))
        with pytest.raises(RuntimeError, match="preparation failed"):
            invoke()
    states = [*setup.states]
    states.extend(
        state for _, _, state in setup.transforms.values() if state is not None
    )
    states.extend(
        state for _, _, group in setup.algorithms.values() for state in group.values()
    )
    assert all(state.array is None for state in states)
    output, offsets = invoke()
    np.testing.assert_array_equal(output, [1, 2, 3, 4, 99, 99, 99])
    np.testing.assert_array_equal(offsets, [0, -3, -3, 1, 99, 99])


def test_structured_proxy_reuses_descriptor_and_clears_pointer():
    import ast
    from pathlib import Path
    from types import SimpleNamespace

    import awkward as ak

    path = Path(ak.__file__).parent / "_connect/cuda/_unionarray.py"
    node = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "_ArrayState"
    )
    namespace = {"np": np}
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    dtype = np.dtype([("signed", np.int64), ("positive", np.int64)])
    state = namespace["_ArrayState"](dtype)
    descriptor = state.__cuda_array_interface__["descr"]
    assert descriptor == dtype.descr

    class Array:
        @property
        def __cuda_array_interface__(self):
            pytest.fail("binding must not reconstruct the array dtype description")

    import gc
    import weakref

    for address, length, contiguous in (
        (4096, 3, True),
        (8192, 65, False),
        (16384, 1, True),
        (32768, 0, True),
    ):
        array = Array()
        array.shape = (length,)
        array.strides = (16 if contiguous else 32,)
        array.flags = SimpleNamespace(c_contiguous=contiguous)
        array.data = SimpleNamespace(ptr=address)
        array.size = length
        reference = weakref.ref(array)
        state.bind(array)
        bound = state.__cuda_array_interface__
        assert state.data_ptr() == (address if length else 0)
        assert len(state) == length
        assert bound["strides"] == (None if contiguous else (32,))
        assert bound["typestr"] == dtype.str
        assert bound["descr"] is descriptor
        # Even a live binding must hold only metadata, never its allocation.
        del array
        gc.collect()
        assert reference() is None
        state.clear()
        assert state.data_ptr() == 0 and len(state) == 0
        assert state.__cuda_array_interface__["descr"] is descriptor
        assert bound["data"] == (address if length else 0, False)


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


@pytest.mark.skipif(sys.platform == "emscripten", reason="requires threads")
@pytest.mark.parametrize("stream", [0, 2, 123])
@pytest.mark.parametrize("kind", ["length", "combine", "nested"])
def test_thread_owned_ptds_cache(stream, kind):
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, current_thread
    from types import SimpleNamespace

    module, _ = kernels()
    namespace = module._Flatten.run.__globals__
    module.cp.cuda.get_current_stream = lambda: SimpleNamespace(ptr=stream)
    records = defaultdict(list)

    class Setup:
        def __init__(self, *args):
            self.workspace = object()
            self.parameter = object()

        def run(self, *args):
            records[current_thread()].append(self)

    namespace["_Flatten"] = namespace["_NestedFill"] = Setup
    barrier = Barrier(2, timeout=30)

    def worker():
        tags = np.zeros(1, dtype=np.int8)
        index = np.zeros(1, dtype=np.int64)
        barrier.wait()
        for _ in range(2):
            if kind == "length":
                module.flatten_length(index, tags, index, 1, index)
            elif kind == "combine":
                module.flatten_combine(tags, index, index, tags, index, 1, index)
            else:
                module.nestedfill_tags_index(tags, index, index, 1, index, 1)
        barrier.wait()

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(worker) for _ in range(2)]
        for future in futures:
            future.result()
    assert len(records) == 2  # genuinely distinct, simultaneously live threads
    setups = []
    for calls in records.values():
        assert len(calls) == 2 and calls[0] is calls[1]
        setups.append(calls[0])
    cache = module._nested_setup if kind == "nested" else module._flatten_setup
    if stream == 2:
        assert setups[0] is not setups[1]
        assert setups[0].workspace is not setups[1].workspace
        assert setups[0].parameter is not setups[1].parameter
        assert cache.cache_info().misses == 2
    else:
        assert setups[0] is setups[1]
        assert cache.cache_info().misses == 1
