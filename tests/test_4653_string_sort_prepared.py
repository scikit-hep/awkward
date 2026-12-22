# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import functools
import gc
import importlib.util
import sys
import weakref
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import awkward as ak
from tests import test_4591_regular_prepared as contract

pytestmark = pytest.mark.thread_unsafe
DTYPES = tuple(
    np.dtype(dtype).str for dtype in (np.uint8, np.int64, np.int64, np.int64)
)


def load_prepared(monkeypatch):
    namespace, buffer, events, current = contract.implementation.__wrapped__()
    cp = namespace["cp"]
    cp.uint8, cp.uint64 = np.uint8, np.uint64
    cp.ascontiguousarray = lambda array: np.ascontiguousarray(array).view(buffer)

    def make_transform(**kwargs):
        events.append(("prepare_prefix",))

        def run(**kw):
            events.append(("prefix", kw["num_items"], current[0]))
            assert kw["stream"].__cuda_stream__() == (0, current[0])
            for i in range(kw["num_items"]):
                kw["d_out"][i] = kw["op"](np.int64(i))

        return run

    def make_sort(**kwargs):
        events.append(("prepare_sort",))

        def run(*, temp_storage, **kw):
            assert kw["stream"].__cuda_stream__() == (0, current[0])
            if temp_storage is None:
                events.append(("query", kw["num_items"]))
                return 64 + kw["num_items"] * 8
            assert temp_storage.nbytes >= 64 + kw["num_items"] * 8

            def compare(a, b):
                return -1 if kw["op"](a, b) else 1 if kw["op"](b, a) else 0

            kw["d_out_keys"][: kw["num_items"]] = sorted(
                range(kw["num_items"]), key=functools.cmp_to_key(compare)
            )
            events.append(("sort", kw["num_items"], current[0]))

        return run

    dependencies = {
        "cuda": {"__path__": []},
        "cuda.compute": {
            "__path__": [],
            "CountingIterator": namespace["CountingIterator"],
            "make_unary_transform": make_transform,
            "make_merge_sort": make_sort,
        },
        "cuda.compute.op": {"make_op_adapter": lambda op: op},
        "awkward._connect.cuda._regulararray": {
            "_ArrayState": namespace["_State"],
            "_Stream": namespace["_Stream"],
        },
    }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    from awkward._nplikes.cupy import Cupy

    monkeypatch.setattr(
        Cupy, "instance", classmethod(lambda cls: SimpleNamespace(_module=cp))
    )
    name = "awkward._connect.cuda._string_sort_prepared"
    path = Path(ak.__file__).parent / "_connect/cuda/_string_sort_prepared.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module, buffer, events, current


@pytest.fixture
def implementation(monkeypatch):
    return load_prepared(monkeypatch)


def arrays(words, buffer, *, strided=False, dtype=np.int64):
    offsets = np.array([0, *np.cumsum([len(word) for word in words])], dtype=dtype)
    data = np.frombuffer(b"".join(words), dtype=np.uint8).view(buffer)
    starts, stops = offsets[:-1].view(buffer), offsets[1:].view(buffer)
    runs = np.zeros(len(words), dtype=dtype).view(buffer)
    if strided:

        def stride(array):
            storage = np.empty(array.size * 2, dtype=array.dtype)
            storage[::2] = array
            return storage[::2].view(buffer)

        starts, stops, runs = map(stride, (starts, stops, runs))
    return data, starts, stops, runs


WORDS = [
    [],
    [b""] * 8,
    [b"a", b"a\x00", b"a\x00\x00", b"", b"\x00", b"\xff", b"\x80"],
    [b"abcdefgh", b"abcdefgh\x00", b"abcdefghb", b"abcdefgha", b"abcdefgh"],
    [b"z" * 10000, b"", b"a", b"", b"b" * 300, b""],
    [b"x" * 128 + b"b", b"x" * 128 + b"a", b"x" * 128, b"x" * 128 + b"a"],
]


@pytest.mark.parametrize("words", WORDS)
@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
def test_prepared_order_matches_stable_bytes(
    implementation, words, ascending, strided, dtype
):
    module, buffer, _, _ = implementation
    values = arrays(words, buffer, strided=strided, dtype=dtype)
    result = module.string_order(*values, len(words), ascending)
    assert result.tolist() == sorted(
        range(len(words)), key=words.__getitem__, reverse=not ascending
    )


def test_changing_buffers_lengths_and_values_reuses_preparation(implementation):
    module, buffer, events, _ = implementation
    for count in (3, 8, 3, 17, 8):
        words = [bytes([97 + (count - i) % 20]) for i in range(count)]
        result = module.string_order(*arrays(words, buffer), count, True)
        assert result.tolist() == sorted(range(count), key=words.__getitem__)
    assert sum(event[0] == "prepare_prefix" for event in events) == 1
    assert sum(event[0] == "prepare_sort" for event in events) == 1
    assert sum(event[0] == "query" for event in events) == 3
    setup = module._setup(0, 1, 11, DTYPES, True)
    assert setup.prefix_buffer.size == 32
    assert all(state.data_ptr() == 0 for state in (*setup.states, setup.prefix_state))


def test_streams_and_directions_have_independent_state(implementation):
    module, buffer, events, current = implementation
    words = [b"z", b"a", b"a\x00", b""]
    for stream in (11, 22, 11):
        current[0] = stream
        for ascending in (False, True):
            result = module.string_order(*arrays(words, buffer), len(words), ascending)
            assert result.tolist() == sorted(
                range(len(words)), key=words.__getitem__, reverse=not ascending
            )
    assert module._setup.cache_info().currsize == 4
    assert sum(event[0] == "prepare_sort" for event in events) == 4


def test_buffers_and_query_cache_are_bounded(implementation, monkeypatch):
    module, buffer, events, _ = implementation
    monkeypatch.setattr(module, "_PREFIX_BYTES", 128)
    monkeypatch.setattr(module, "_WORKSPACE_BYTES", 128)
    for count in (*range(1, 12), 100, 1):
        module.string_order(*arrays([b"x"] * count, buffer), count, True)
    setup = module._setup(0, 1, 11, DTYPES, True)
    assert setup.prefix_buffer.nbytes <= 128
    assert setup.workspace.nbytes <= 128
    assert len(setup.workspace_sizes) == 8
    assert sum(event[0] == "prepare_sort" for event in events) == 1
    assert sum(event == ("query", 1) for event in events) == 2


def test_inputs_are_not_retained_after_submission(implementation):
    module, buffer, _, _ = implementation
    values = arrays([b"z", b"a", b"a\x00"], buffer)
    references = [weakref.ref(value) for value in values]
    module.string_order(*values, 3, True)
    del values
    gc.collect()
    assert all(reference() is None for reference in references)


def test_empty_order_does_not_materialize_inputs(implementation, monkeypatch):
    module, _, _, _ = implementation

    def forbidden(*args):
        raise AssertionError("empty sort must not materialize input buffers")

    monkeypatch.setattr(module, "maybe_materialize", forbidden)
    assert module.string_order(None, None, None, None, 0, True).size == 0
    assert module._setup.cache_info().currsize == 0


def test_group_runs_remain_separate(implementation):
    module, buffer, _, _ = implementation
    words = [b"z", b"a", b"b", b"a", b"z", b"a"]
    data, starts, stops, _ = arrays(words, buffer)
    runs = np.array([0, 0, 2, 2, 4, 4], dtype=np.int64).view(buffer)
    for ascending in (False, True):
        result = module.string_order(data, starts, stops, runs, len(words), ascending)
        expected = [
            i
            for start in (0, 2, 4)
            for i in sorted(
                range(start, start + 2), key=words.__getitem__, reverse=not ascending
            )
        ]
        assert result.tolist() == expected


def test_cache_entry_count_is_bounded(implementation, monkeypatch):
    module, buffer, _, current = implementation
    monkeypatch.setattr(
        module.cp.cuda, "get_current_stream", lambda: SimpleNamespace(ptr=current[0])
    )
    for ptr in range(11, 23):
        current[0] = ptr
        assert module.string_order(*arrays([b"b", b"a"], buffer), 2, True).tolist() == [
            1,
            0,
        ]
        assert module._setup.cache_info().currsize <= 8
    assert module._setup.cache_info().currsize == 8


def test_per_thread_stream_handle_has_separate_owners(implementation, monkeypatch):
    module, buffer, events, current = implementation
    current[0] = 2
    monkeypatch.setattr(
        module.cp.cuda, "get_current_stream", lambda: SimpleNamespace(ptr=2)
    )
    owners = [object(), object()]
    for owner in (owners[0], owners[1], owners[0]):
        monkeypatch.setattr(module, "current_thread", lambda owner=owner: owner)
        result = module.string_order(*arrays([b"b", b"a"], buffer), 2, True)
        assert result.tolist() == [1, 0]
    assert module._setup.cache_info().currsize == 2
    assert sum(event[0] == "prepare_sort" for event in events) == 2


@pytest.mark.parametrize("stage", ["prefix", "sort"])
def test_failed_submission_clears_bindings_and_retries(
    implementation, monkeypatch, stage
):
    module, buffer, _, _ = implementation
    words = [b"z", b"a", b"a\x00"]
    module.string_order(*arrays(words, buffer), 3, True)
    setup = module._setup(0, 1, 11, DTYPES, True)

    def fail(**kwargs):
        raise RuntimeError("launch failed")

    with monkeypatch.context() as patch:
        patch.setattr(setup, "transform" if stage == "prefix" else "sorter", fail)
        with pytest.raises(RuntimeError, match="launch failed"):
            module.string_order(*arrays(words, buffer), 3, True)
    assert all(state.data_ptr() == 0 for state in (*setup.states, setup.prefix_state))
    assert module.string_order(*arrays(words, buffer), 3, True).tolist() == [1, 2, 0]
