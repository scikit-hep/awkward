# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""CPU contract checks and host execution of the actual CCCL operator bodies.

Host substitutes do not test GPU compilation or execution; tests-cuda runs the
same case inventory through real CUDA dispatch.
"""

import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import awkward as ak
from awkward._backends.numpy import NumpyBackend

yaml = pytest.importorskip("yaml")
ROOT = Path(__file__).resolve().parents[1]
# Match the installed package covered by --cov=awkward in CI.
CUDA_SOURCE = Path(ak.__file__).resolve().parent / "_connect/cuda"
FUNCTIONS = {"awkward_IndexedArray_simplify": "awkward_IndexedArray_simplify"}

DTYPES = {"int32_t": np.int32, "uint32_t": np.uint32, "int64_t": np.int64}


def cases():
    specifications = yaml.safe_load((ROOT / "kernel-specification.yml").read_text())[
        "kernels"
    ]
    data = {
        x["name"]: x["tests"]
        for x in json.loads((ROOT / "kernel-test-data.json").read_text())["unit-tests"]
    }
    # Width-specific extremes are filtered per specialization below.
    data["awkward_IndexedArray_simplify"].extend(
        [
            {
                "inputs": {
                    "outerindex": [-1, -9, -9223372036854775808],
                    "innerindex": [],
                    "outerlength": 3,
                    "innerlength": 0,
                },
                "outputs": {"toindex": [-1, -1, -1, 123, 123, 123]},
                "error": False,
                "message": "",
            },
            {
                "inputs": {
                    "outerindex": [4294967295, 0],
                    "innerindex": [1],
                    "outerlength": 2,
                    "innerlength": 1,
                },
                "outputs": {"toindex": [123, 123, 123, 123, 123]},
                "error": True,
                "message": "index out of range",
            },
            {
                "inputs": {
                    "outerindex": [9223372036854775807, 0],
                    "innerindex": [1],
                    "outerlength": 2,
                    "innerlength": 1,
                },
                "outputs": {"toindex": [123, 123, 123, 123, 123]},
                "error": True,
                "message": "index out of range",
            },
            {
                "inputs": {
                    "outerindex": [0, 1, 99],
                    "innerindex": [4294967295, 2147483648],
                    "outerlength": 2,
                    "innerlength": 2,
                },
                "outputs": {"toindex": [4294967295, 2147483648, 123, 123, 123]},
                "error": False,
                "message": "",
            },
            {
                "inputs": {
                    "outerindex": [0, 1],
                    "innerindex": [-9223372036854775808, 9223372036854775807],
                    "outerlength": 2,
                    "innerlength": 2,
                },
                "outputs": {
                    "toindex": [
                        -9223372036854775808,
                        9223372036854775807,
                        123,
                        123,
                        123,
                    ]
                },
                "error": False,
                "message": "",
            },
        ]
    )
    output = []
    for spec in specifications:
        if spec["name"] not in FUNCTIONS:
            continue
        for specialization in spec["specializations"]:
            for i, case in enumerate(data[spec["name"]]):
                valid = True
                for argument in specialization["args"]:
                    if "List[" in argument["type"]:
                        dtype = next(
                            v for k, v in DTYPES.items() if k in argument["type"]
                        )
                        values = case["inputs"].get(
                            argument["name"], case["outputs"].get(argument["name"], [])
                        )
                        limits = np.iinfo(dtype)
                        if any(x < limits.min or x > limits.max for x in values):
                            valid = False
                if valid:
                    output.append(
                        pytest.param(
                            spec["name"],
                            specialization,
                            case,
                            id=f"{specialization['name']}-{i}",
                        )
                    )
    return output


CASES = cases()


def arguments(specialization, case):
    values = []
    outputs = []
    key = []
    for argument in specialization["args"]:
        name = argument["name"]
        if "List[" in argument["type"]:
            dtype = next(v for k, v in DTYPES.items() if k in argument["type"])
            key.append(dtype)
            if argument["dir"] == "out":
                sentinel = np.iinfo(dtype).max - 2
                value = np.full(len(case["outputs"][name]) + 8, sentinel, dtype=dtype)
                outputs.append(len(values))
            else:
                value = np.array(case["inputs"][name], dtype=dtype)
            values.append(value)
        else:
            values.append(case["inputs"][name])
    return values, outputs, key


class _DeviceArray(np.ndarray):
    reads = 0

    def get(self):
        type(self).reads += 1
        return np.asarray(self).copy()


class _Counting:
    def __init__(self, start):
        self.start = start


class _Discard:
    pass


def host_implementation():
    def array_factory(function):
        def allocate(*args, **kwargs):
            return function(*args, **kwargs).view(_DeviceArray)

        return allocate

    cp = SimpleNamespace(
        **{name: array_factory(getattr(np, name)) for name in ("empty", "asarray")},
        int64=np.int64,
        cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=123)),
    )

    def transform(*, d_in, d_out, op, num_items, stream):
        assert stream.__cuda_stream__() == (0, 123)
        for i in range(num_items):
            value = op(np.int64(d_in.start + i))
            if not isinstance(d_out, _Discard):
                d_out[i] = value

    def reduce(*, d_in, d_out, num_items, h_init, **kwargs):
        assert isinstance(d_in, np.ndarray)
        assert d_in.dtype == np.dtype(np.int64)
        assert kwargs["stream"].__cuda_stream__() == (0, 123)
        d_out[0] = min([int(h_init), *(int(d_in[i]) for i in range(num_items))])

    tree = ast.parse((CUDA_SOURCE / "_compute.py").read_text())
    body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "awkward_IndexedArray_simplify"
    ]
    namespace = {
        "__name__": "awkward._connect.cuda._compute",
        "np": np,
        "cp": cp,
        "SimpleNamespace": SimpleNamespace,
        "CountingIterator": _Counting,
        "DiscardIterator": _Discard,
        "OpKind": SimpleNamespace(MINIMUM=1),
        "unary_transform": transform,
        "reduce_into": reduce,
    }
    exec(
        compile(
            ast.Module(body=body, type_ignores=[]),
            str(CUDA_SOURCE / "_compute.py"),
            "exec",
        ),
        namespace,
    )
    return namespace


@pytest.fixture(scope="module")
def implementation():
    return host_implementation()


def assert_error(actual, expected):
    assert (actual is None or actual.str is None) == (
        expected is None or expected.str is None
    )
    if expected is not None and expected.str is not None:
        assert actual.str == expected.str
        assert actual.id == expected.id
        assert actual.attempt == expected.attempt


@pytest.mark.parametrize("name,specialization,case", CASES)
def test_cpu_parity(name, specialization, case, implementation):
    args, outputs, key = arguments(specialization, case)
    expected_args = copy.deepcopy(args)
    expected = NumpyBackend.instance()[(name, *key)](*expected_args)
    assert bool(expected.str) == bool(case["error"])
    _DeviceArray.reads = 0
    actual = implementation[FUNCTIONS[name]](*args)
    assert_error(actual, expected)
    for i in outputs:
        np.testing.assert_array_equal(args[i], expected_args[i])
    assert _DeviceArray.reads <= 1


def test_raw_dispatch_removed():
    tree = ast.parse((ROOT / "dev/generate-kernel-signatures.py").read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "cuda_kernels_impl" for t in n.targets
        )
    )
    assert FUNCTIONS.keys().isdisjoint(ast.literal_eval(node.value))


@pytest.fixture(scope="module")
def compute_backend(implementation):
    class ComputeOnHost(NumpyBackend):
        def _new_kernel(self, key):
            if key[0] in FUNCTIONS:
                return implementation[FUNCTIONS[key[0]]]
            return super()._new_kernel(key)

    backend = object.__new__(ComputeOnHost)
    backend.__init__()
    return backend


@pytest.mark.parametrize("outer_dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("inner_dtype", [np.int32, np.uint32, np.int64])
@pytest.mark.parametrize("option", [False, True])
def test_public_simplification(compute_backend, outer_dtype, inner_dtype, option):
    inner_class = (
        ak.contents.IndexedOptionArray
        if option and inner_dtype != np.uint32
        else ak.contents.IndexedArray
    )
    inner_values = (
        [2, -1, 0] if inner_class is ak.contents.IndexedOptionArray else [2, 1, 0]
    )
    inner = inner_class(
        ak.index.Index(np.asarray(inner_values, dtype=inner_dtype)),
        ak.contents.NumpyArray(np.asarray([10, 20, 30])),
    )
    outer_values = [1, -1, 0] if option and outer_dtype != np.uint32 else [1, 0, 2]
    outer = ak.index.Index(np.asarray(outer_values, dtype=outer_dtype))
    outer_class = ak.contents.IndexedOptionArray if option else ak.contents.IndexedArray
    expected = outer_class.simplified(outer, inner).to_list()
    inner._backend = compute_backend
    assert outer_class.simplified(outer, inner).to_list() == expected
    with pytest.raises(ValueError, match="index out of range"):
        outer_class.simplified(
            ak.index.Index(np.asarray([1, 3], dtype=outer_dtype)), inner
        )


def large_case(length, error_at):
    rng = np.random.default_rng(2026)
    outer = rng.integers(-1, 64, size=length, dtype=np.int64)
    if error_at is not None:
        outer[error_at] = 64
        if error_at + 1 < length:
            outer[error_at + 1] = 99
    inner = rng.integers(-7, 100, size=64, dtype=np.int64)
    return [np.full(length + 7, 123, dtype=np.int64), outer, length, inner, inner.size]


@pytest.mark.parametrize(
    "length,error_at", [(33, None), (257, 0), (4097, 256), (4097, 4096)]
)
def test_first_error_across_blocks(implementation, length, error_at):
    args = large_case(length, error_at)
    expected_args = copy.deepcopy(args)
    expected = NumpyBackend.instance()[
        ("awkward_IndexedArray_simplify", np.int64, np.int64, np.int64)
    ](*expected_args)
    actual = implementation["awkward_IndexedArray_simplify"](*args)
    assert_error(actual, expected)
    np.testing.assert_array_equal(args[0], expected_args[0])


@pytest.fixture(scope="module")
def prepared_implementation():
    import weakref
    from functools import lru_cache
    from threading import RLock

    registry = weakref.WeakValueDictionary()
    events = []

    class Buffer(_DeviceArray):
        @property
        def __cuda_array_interface__(self):
            registry[self.ctypes.data] = self
            return {
                "shape": self.shape,
                "strides": None,
                "typestr": self.dtype.str,
                "data": (self.ctypes.data, False),
                "version": 3,
            }

    def prepare(**kwargs):
        events.append(("prepare",))
        operation = kwargs["op"]

        def launch(**kwargs):
            import time

            time.sleep(0.0001)
            events.append(("transform", kwargs["num_items"]))
            for i in range(kwargs["num_items"]):
                value = operation(i)
                if not isinstance(kwargs["d_out"], _Discard):
                    kwargs["d_out"][i] = value

        return launch

    def prepare_reduce(**kwargs):
        events.append(("prepare_reduce",))

        def launch(*, temp_storage, **kwargs):
            if temp_storage is None:
                events.append(("workspace_query",))
                return 64
            events.append(("reduce", kwargs["num_items"]))
            result = int(kwargs["h_init"])
            assert isinstance(kwargs["d_in"], _Counting)
            assert kwargs["d_in"].start == 0
            for row in range(kwargs["num_items"]):
                result = kwargs["op"](result, np.int64(row))
            kwargs["d_out"][0] = result
            return 64

        return launch

    def empty(length, dtype):
        events.append(("allocate", length, np.dtype(dtype).str))
        return np.empty(length, dtype=dtype).view(Buffer)

    buffer_type = Buffer
    namespace = {
        "np": np,
        "cp": SimpleNamespace(
            empty=empty,
            asarray=lambda values, dtype: np.asarray(values, dtype=dtype).view(
                buffer_type
            ),
            int64=np.int64,
            uint8=np.uint8,
            cuda=SimpleNamespace(
                get_current_stream=lambda: SimpleNamespace(ptr=123),
                runtime=SimpleNamespace(getDevice=lambda: 0),
                driver=SimpleNamespace(ctxGetCurrent=lambda: 1),
            ),
        ),
        "lru_cache": lru_cache,
        "RLock": RLock,
        "_setup_lock": RLock(),
        "CountingIterator": _Counting,
        "DiscardIterator": _Discard,
        "OpKind": SimpleNamespace(MINIMUM=1),
        "make_op_adapter": lambda op: op,
        "make_unary_transform": prepare,
        "make_reduce_into": prepare_reduce,
    }
    namespace["__name__"] = "awkward._connect.cuda._indexedarray"
    path = CUDA_SOURCE / "_indexedarray.py"
    tree = ast.parse(path.read_text())
    body = [
        node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    state = namespace["_ArrayState"]
    state.__getitem__ = lambda self, i: registry[self.data_ptr()][i]
    state.__setitem__ = lambda self, i, value: registry[self.data_ptr()].__setitem__(
        i, value
    )
    return namespace, Buffer, events


@pytest.mark.parametrize("name,specialization,case", CASES)
def test_prepared_cpu_parity(name, specialization, case, prepared_implementation):
    namespace, buffer, _ = prepared_implementation
    args, outputs, key = arguments(specialization, case)
    expected_args = copy.deepcopy(args)
    expected = NumpyBackend.instance()[(name, *key)](*expected_args)
    device = [x.copy().view(buffer) if isinstance(x, np.ndarray) else x for x in args]
    if args[2] == 0:
        return
    row, attempt = namespace["simplify_status"](*device).get().tolist()
    assert (row < args[2]) == bool(expected.str)
    if expected.str:
        assert (row, attempt) == (expected.id, expected.attempt)
    for i in outputs:
        np.testing.assert_array_equal(device[i], expected_args[i])


@pytest.mark.parametrize("length", [1, 32, 64, 65, 129, 4097])
@pytest.mark.parametrize("error_row", [None, 0, 63, 64, 128])
def test_prepared_partial_output_and_scratch(
    length, error_row, prepared_implementation
):
    namespace, buffer, events = prepared_implementation
    outer = (np.arange(length, dtype=np.int64) % 3).view(buffer)
    inner = np.asarray([-7, 10, 20], dtype=np.int64).view(buffer)
    if error_row is not None and error_row < length:
        outer[error_row] = 3
        outer[-1] = 99
    output = np.full(length + 3, 123, dtype=np.int64).view(buffer)
    expected = output.copy()
    error = NumpyBackend.instance()[
        "awkward_IndexedArray_simplify", np.int64, np.int64, np.int64
    ](expected, outer, length, inner, len(inner))
    events.clear()
    row, attempt = namespace["simplify_status"](
        output, outer, length, inner, len(inner)
    ).get()
    np.testing.assert_array_equal(output, expected)
    if error.str:
        assert (row, attempt) == (error.id, error.attempt)
    else:
        assert row == length
    transforms = [event for event in events if event[0] == "transform"]
    if length <= 64:
        assert transforms == [("transform", 1)]
        assert not any(event[0] == "reduce" for event in events)
    else:
        assert transforms == [("transform", length)]
        assert ("reduce", length) in events
        assert not any(event[:2] == ("allocate", length) for event in events)


def test_prepared_reuse_lifetimes_and_concurrent_calls(prepared_implementation):
    import gc
    import weakref
    from concurrent.futures import ThreadPoolExecutor

    namespace, buffer, events = prepared_implementation

    def run(value):
        outer = (np.arange(129, dtype=np.int64) % 3).view(buffer)
        inner = np.asarray([value, -7, 20], dtype=np.int64).view(buffer)
        output = np.full(132, 123, dtype=np.int64).view(buffer)
        if value % 2:
            outer[64] = 3
            outer[100] = 99
        expected = output.copy()
        error = NumpyBackend.instance()[
            "awkward_IndexedArray_simplify", np.int64, np.int64, np.int64
        ](expected, outer, 129, inner, 3)
        references = [weakref.ref(x) for x in (outer, inner, output)]
        row, attempt = namespace["simplify_status"](output, outer, 129, inner, 3).get()
        np.testing.assert_array_equal(output, expected)
        if error.str:
            assert (row, attempt) == (error.id, error.attempt)
        else:
            assert row == 129
        return references

    run(0)
    events.clear()
    with ThreadPoolExecutor(max_workers=4) as executor:
        references = list(executor.map(run, range(12)))
    gc.collect()
    assert all(reference() is None for group in references for reference in group)
    assert not any(event[0].startswith("prepare") for event in events)


@pytest.mark.parametrize("name,specialization,case", CASES)
def test_prepared_production_dispatch(
    name, specialization, case, prepared_implementation, implementation, monkeypatch
):
    import sys
    from types import ModuleType

    namespace, buffer, _ = prepared_implementation
    module = ModuleType("awkward._connect.cuda._indexedarray")
    module.simplify_status = namespace["simplify_status"]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    args, outputs, key = arguments(specialization, case)
    expected = copy.deepcopy(args)
    error = NumpyBackend.instance()[(name, *key)](*expected)
    device = [x.view(buffer) if isinstance(x, np.ndarray) else x for x in args]
    actual = implementation[name](*device)
    assert_error(actual, error)
    for i in outputs:
        np.testing.assert_array_equal(device[i], expected[i])


def test_prepared_descriptor_lengths(prepared_implementation):
    namespace, buffer, _ = prepared_implementation
    assert namespace["_Stream"]().__cuda_stream__() == (0, 123)
    state = namespace["_ArrayState"](np.int64)
    assert len(state) == 0
    array = np.arange(7, dtype=np.int64).view(buffer)
    state.bind(array)
    assert len(state) == 7
    assert state.data_ptr() == array.ctypes.data
    state.clear()
    assert len(state) == 0
    assert state.data_ptr() == 0


@pytest.mark.parametrize("length", [32, 129, 4096])
def test_compact_scratch_and_workspace_sizing_reuse(length, prepared_implementation):
    namespace, buffer, events = prepared_implementation
    namespace["_setup"].cache_clear()
    outer = (np.arange(length, dtype=np.int64) % 3).view(buffer)
    inner = np.array([-7, 10, 20], dtype=np.int64).view(buffer)
    output = np.full(length + 3, 123, dtype=np.int64).view(buffer)
    for _ in range(2):
        events.clear()
        status = namespace["simplify_status"](output, outer, length, inner, len(inner))
        assert status.shape == (2,)
        assert status.get().tolist() == [length, np.iinfo(np.int64).max]
        allocations = [event for event in events if event[0] == "allocate"]
        assert allocations == (
            []
            if length <= 64
            else [
                ("allocate", 64, np.dtype(np.uint8).str),
            ]
        )
        queries = [event for event in events if event[0] == "workspace_query"]
        assert len(queries) == (1 if length > 64 else 0)
        np.testing.assert_array_equal(output[:length], inner[outer])
        np.testing.assert_array_equal(output[length:], [123, 123, 123])


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64])
def test_actual_fused_operator_is_associative(dtype, prepared_implementation):
    import itertools

    namespace, buffer, _ = prepared_implementation
    values = np.array([0, 1, 3, 0, 99, 2], dtype=dtype).view(buffer)
    if dtype is not np.uint32:
        values[1] = -1
    setup = namespace["_Simplify"](np.int64, dtype, np.int64)
    status = np.array([0, 0, len(values), 3], dtype=np.int64).view(buffer)
    setup.status.bind(status)
    setup.outer.bind(values)
    try:
        domain = range(len(values) + 1)
        op = setup.combine
        for a, b, c in itertools.product(domain, repeat=3):
            assert op(op(a, b), c) == op(a, op(b, c))
            assert op(a, b) == op(b, a)
    finally:
        setup.outer.clear()
        setup.status.clear()


@pytest.mark.parametrize("values", [[], [0, -1, 2, -3]])
def test_null_count_reduction_uses_current_stream_and_output_width(values):
    source = Path(ak.__file__).parent / "_connect/cuda/_compute.py"
    node = next(
        x
        for x in ast.parse(source.read_text()).body
        if isinstance(x, ast.FunctionDef) and x.name == "awkward_IndexedArray_numnull"
    )
    node.body = [x for x in node.body if not isinstance(x, ast.ImportFrom)]
    stream = object()

    def transform(array, op):
        result = [op(x) for x in array]
        assert all(isinstance(x, np.int64) for x in result)
        return result

    def reduce(**kwargs):
        assert kwargs["stream"] is stream
        kwargs["d_out"][0] = sum(kwargs["d_in"])

    namespace = {
        "np": np,
        "TransformIterator": transform,
        "reduce_into": reduce,
        "OpKind": SimpleNamespace(PLUS=0),
        "_Stream": lambda: stream,
    }
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    output = np.full(2, 0x1234567800000000, dtype=np.int64)
    namespace[node.name](output[:1], np.array(values, dtype=np.int64), len(values))
    assert output.tolist() == [sum(x < 0 for x in values), 0x1234567800000000]


@pytest.mark.parametrize(
    "length,error_row", [(32, None), (32, 1), (129, None), (129, 100)]
)
def test_deferred_prepared_registration_has_no_host_read(
    length, error_row, prepared_implementation, implementation, monkeypatch
):
    import sys
    from types import ModuleType

    import awkward._connect.cuda as cuda
    from awkward._connect.cuda._index_guard import _defer_simplify

    namespace, buffer, _ = prepared_implementation
    module = ModuleType("awkward._connect.cuda._indexedarray")
    module.simplify_status = namespace["simplify_status"]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    registered = []

    def register(status, decode, *, stream, keepalive):
        registered.append((status, decode, keepalive))
        return "completion"

    monkeypatch.setattr(cuda, "defer_status", register)
    args = large_case(length, error_row)
    device = [x.copy().view(buffer) if isinstance(x, np.ndarray) else x for x in args]
    expected = copy.deepcopy(args)
    error = NumpyBackend.instance()[
        "awkward_IndexedArray_simplify", np.int64, np.int64, np.int64
    ](*expected)
    token = _defer_simplify.set(True)
    _DeviceArray.reads = 0
    try:
        assert implementation["awkward_IndexedArray_simplify"](*device) == "completion"
    finally:
        _defer_simplify.reset(token)
    assert _DeviceArray.reads == 0
    status, decode, keepalive = registered[0]
    actual = decode(status.tolist())
    assert (actual is not None) == bool(error.str)
    if actual is not None:
        assert isinstance(actual, cuda._OwnedError)
        assert type(actual.error) is ValueError
        assert actual.error.__traceback__ is None
        assert (actual.error.id, actual.error.attempt) == (error.id, error.attempt)
    assert len(keepalive) == (4 if length > 64 else 3)
    np.testing.assert_array_equal(device[0], expected[0])


def test_varying_shapes_reuse_compiled_operators(prepared_implementation):
    namespace, buffer, events = prepared_implementation
    namespace["_setup"].cache_clear()
    events.clear()
    for length in [1, 64, 65, *range(66, 110), 32, 4097, 65]:
        innerlength = length % 11 + 1
        inner = np.arange(innerlength, dtype=np.int64).view(buffer)
        outer = (np.arange(length, dtype=np.int64) % innerlength).view(buffer)
        output = np.full(length + 2, -123, dtype=np.int64).view(buffer)
        status = namespace["simplify_status"](output, outer, length, inner, innerlength)
        assert status.get().tolist() == [length, np.iinfo(np.int64).max]
        np.testing.assert_array_equal(output[:length], inner[outer])
        assert output[length:].tolist() == [-123, -123]
    assert namespace["_setup"].cache_info().misses == 1
    assert events.count(("prepare",)) == 2  # small and write
    assert events.count(("prepare_reduce",)) == 1
