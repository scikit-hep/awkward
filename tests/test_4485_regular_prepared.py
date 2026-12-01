# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import ast
import gc
import importlib.util
import json
import subprocess
import weakref
from functools import lru_cache
from pathlib import Path
from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

import awkward as ak

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
CUDA = Path(ak.__file__).parent / "_connect/cuda"
NAMES = {
    "awkward_RegularArray_getitem_carry": "carry",
    "awkward_RegularArray_getitem_next_array": "next_array",
    "awkward_RegularArray_getitem_next_range": "next_range",
}
SPECS = {
    x["name"]: x
    for x in yaml.safe_load((ROOT / "kernel-specification.yml").read_text())["kernels"]
    if x["name"] in NAMES
}
DATA = {
    x["name"]: x["tests"]
    for x in json.loads((ROOT / "kernel-test-data.json").read_text())["unit-tests"]
    if x["name"] in NAMES
}


def cases():
    return [
        pytest.param(name, case, id=f"{name}-{i}")
        for name, rows in DATA.items()
        for i, case in enumerate(rows)
    ]


@pytest.fixture
def implementation():
    registry = weakref.WeakValueDictionary()
    events = []
    streams = {ptr: SimpleNamespace(ptr=ptr) for ptr in (11, 22)}
    current = [11]

    class Buffer(np.ndarray):
        @property
        def __cuda_array_interface__(self):
            registry[self.ctypes.data] = self
            return {
                "shape": self.shape,
                "strides": self.strides,
                "typestr": self.dtype.str,
                "data": (self.ctypes.data, False),
                "version": 3,
            }

        def fill(self, value):
            events.append(("fill", value, current[0]))
            super().fill(value)

    def empty(size, dtype):
        events.append(("empty", size, current[0]))
        return np.empty(size, dtype=dtype).view(Buffer)

    class Counting:
        def __init__(self, start):
            self.start = start

    def make(**kwargs):
        events.append(("prepare",))

        def call(**kw):
            events.append(
                ("launch", kw["num_items"], kw["stream"].__cuda_stream__()[1])
            )
            for i in range(kw["num_items"]):
                kw["op"](np.int64(i))

        return call

    namespace = {
        "np": np,
        "cp": SimpleNamespace(
            empty=empty,
            int64=np.int64,
            cuda=SimpleNamespace(
                get_current_stream=lambda: streams[current[0]],
                runtime=SimpleNamespace(getDevice=lambda: 0),
                driver=SimpleNamespace(ctxGetCurrent=lambda: 1),
            ),
        ),
        "lru_cache": lru_cache,
        "RLock": RLock,
        "_setup_lock": RLock(),
        "CountingIterator": Counting,
        "DiscardIterator": object,
        "make_unary_transform": make,
        "make_op_adapter": lambda op: op,
    }
    for file, names in (
        ("_regulararray.py", {"_ArrayState", "_Stream"}),
        ("_regular_prepared.py", None),
    ):
        tree = ast.parse((CUDA / file).read_text())
        body = [
            node
            for node in tree.body
            if isinstance(node, (ast.ClassDef, ast.FunctionDef))
            and (names is None or node.name in names)
        ]
        exec(
            compile(ast.Module(body=body, type_ignores=[]), str(CUDA / file), "exec"),
            namespace,
        )
    state = namespace["_State"]
    state.__getitem__ = lambda self, i: registry[self.data_ptr()][i]
    state.__setitem__ = lambda self, i, v: registry[self.data_ptr()].__setitem__(i, v)
    return namespace, Buffer, events, current


@pytest.fixture(scope="module")
def eager_functions():
    spec = importlib.util.spec_from_file_location(
        "regular_benchmark", ROOT / "studies/regular_prepared/compare.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    original = subprocess.check_output(
        [
            "git",
            "-C",
            str(ROOT),
            "show",
            f"{driver.BASE}:src/awkward/_connect/cuda/_compute.py",
        ],
        text=True,
    )
    module = SimpleNamespace(cp=np)
    driver.restore(module, original)
    return module


@pytest.mark.parametrize("name,case", cases())
def test_prepared_spec_and_untouched_tails(implementation, eager_functions, name, case):
    namespace, buffer, _, _ = implementation
    reference = {}
    exec(SPECS[name]["definition"], reference)
    args, expected = [], []
    for arg in SPECS[name]["specializations"][0]["args"]:
        key = arg["name"]
        if "List[" in arg["type"]:
            if arg["dir"] == "out":
                value = np.full(len(case["outputs"][key]) + 8, 123456, dtype=np.int64)
            else:
                value = np.array(case["inputs"][key], dtype=np.int64)
            args.append(value.view(buffer))
            expected.append(value.copy())
        else:
            args.append(case["inputs"][key])
            expected.append(case["inputs"][key])
    reference[name](*expected)
    from awkward._backends.numpy import NumpyBackend

    native = [x.copy() if isinstance(x, np.ndarray) else x for x in expected]
    # Reset outputs independently; comparing only already-computed values could
    # let a missing native write pass unnoticed.
    for i, arg in enumerate(SPECS[name]["specializations"][0]["args"]):
        if arg["dir"] == "out":
            native[i].fill(123456)
    key = (name, *(x.dtype.type for x in native if isinstance(x, np.ndarray)))
    error = NumpyBackend.instance()[key](*native)
    assert error is None or error.str is None
    for value, wanted in zip(native, expected, strict=True):
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, wanted)
    eager = [x.copy() if isinstance(x, np.ndarray) else x for x in expected]
    for i, arg in enumerate(SPECS[name]["specializations"][0]["args"]):
        if arg["dir"] == "out":
            eager[i].fill(123456)
    getattr(eager_functions, name)(*eager)
    for value, wanted in zip(eager, expected, strict=True):
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, wanted)
    namespace[NAMES[name]](*args)
    for actual, wanted in zip(args, expected, strict=True):
        if isinstance(actual, np.ndarray):
            np.testing.assert_array_equal(actual, wanted)


def test_reuse_parameter_updates_stream_isolation_and_release(implementation):
    namespace, buffer, events, current = implementation
    for ptr in (11, 22, 11):
        current[0] = ptr
        source = np.array([1, 0, 123], dtype=np.int64).view(buffer)
        output = np.full(11, 99, dtype=np.int64).view(buffer)
        advanced = np.full(11, 99, dtype=np.int64).view(buffer)
        refs = [weakref.ref(x) for x in (source, output, advanced)]
        namespace["next_array"](output, advanced, source, 2, 2, 4)
        namespace["next_array"](output, advanced, source, 2, 2, 4)
        namespace["next_array"](output, advanced, source, 2, 2, 8)
        np.testing.assert_array_equal(output, [1, 0, 9, 8, *([99] * 7)])
        del source, output, advanced
        gc.collect()
        assert all(ref() is None for ref in refs)
    assert sum(event[0] == "prepare" for event in events) == 2
    # Each stream fills 4 then 8; returning to stream 11 fills 4 then 8 again.
    assert [x[1:] for x in events if x[0] == "fill"] == [
        (4, 11),
        (8, 11),
        (4, 22),
        (8, 22),
        (4, 11),
        (8, 11),
    ]


def test_range_reuses_factory_for_changing_signed_values(implementation):
    namespace, buffer, events, _ = implementation
    for length, width, size, start, step in (
        (2, 3, 8, 7, -2),
        (4, 2, 9, -3, 2),
        (1, 5, 0, 4, 0),
    ):
        output = np.full(length * width + 3, 99, dtype=np.int64).view(buffer)
        namespace["next_range"](output, start, step, length, size, width)
        expected = [
            i * size + start + j * step for i in range(length) for j in range(width)
        ]
        np.testing.assert_array_equal(output, [*expected, 99, 99, 99])
    assert sum(event[0] == "prepare" for event in events) == 1


def test_failure_clears_caller_bindings_and_retries_parameters(implementation):
    namespace, buffer, _, _ = implementation
    output = np.zeros(8, dtype=np.int64).view(buffer)
    source = np.zeros(2, dtype=np.int64).view(buffer)
    namespace["next_array"](output, output.copy(), source, 2, 2, 4)
    setup = namespace["_setup"](0, 1, 11, "array", ("<i8",) * 3)
    original = setup.transform
    setup.transform = lambda **kwargs: (_ for _ in ()).throw(
        RuntimeError("launch failed")
    )
    with pytest.raises(RuntimeError, match="launch failed"):
        namespace["next_array"](output, output.copy(), source, 2, 2, 8)
    assert setup.last_parameters is None
    assert all(state.data_ptr() == 0 for state in setup.states)
    setup.transform = original
    namespace["next_array"](output, output.copy(), source, 2, 2, 8)


def test_concurrent_streams_serialize_shared_native_descriptor(
    implementation, monkeypatch
):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    namespace, buffer, _, _ = implementation
    local = threading.local()
    monkeypatch.setattr(
        namespace["cp"].cuda, "get_current_stream", lambda: local.stream
    )

    class SharedNative:
        def __call__(self, **kwargs):
            self.operation = kwargs["op"]
            # Model a cached native object's mutable descriptor binding while
            # another host thread attempts to submit on a different stream.
            time.sleep(0.001)
            for i in range(kwargs["num_items"]):
                self.operation(np.int64(i))

    shared = SharedNative()
    namespace["make_unary_transform"] = lambda **kwargs: shared

    def run(ptr):
        local.stream = SimpleNamespace(ptr=ptr)
        for i in range(12):
            source = np.array([ptr, ptr + 1], dtype=np.int64).view(buffer)
            out = np.zeros(4, dtype=np.int64).view(buffer)
            adv = np.zeros(4, dtype=np.int64).view(buffer)
            size = i + 4
            namespace["next_array"](out, adv, source, 2, 2, size)
            np.testing.assert_array_equal(
                out, [ptr, ptr + 1, size + ptr, size + ptr + 1]
            )

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, (11, 22)))
    assert namespace["_setup"].cache_info().currsize == 2


@pytest.mark.parametrize("queue", [None, [], [object()]])
def test_benchmark_completion_with_and_without_invocation_queue(queue):
    spec = importlib.util.spec_from_file_location(
        "regular_completion", ROOT / "studies/regular_prepared/compare.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    events = []
    stream = SimpleNamespace(ptr=123, synchronize=lambda: events.append("fence"))

    def drain(actual):
        assert actual is stream
        actual.synchronize()
        events.append("drain")

    cuda = SimpleNamespace(
        cuda_streamptr_to_contexts={123: (object(), queue)}
        if queue is not None
        else {},
        synchronize_cuda=drain,
    )
    driver.finish_stream(cuda, stream)
    assert events == (["fence", "drain"] if queue else ["fence"])
