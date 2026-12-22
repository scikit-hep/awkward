# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
import itertools
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

import awkward as ak

spec = importlib.util.spec_from_file_location(
    "carry_prepared_contract", Path(__file__).with_name("test_4591_regular_prepared.py")
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
prepared_implementation = contract.implementation

# Import replacement and the CuPy singleton are shared process state.
pytestmark = pytest.mark.thread_unsafe


def eager(source, length, copied):
    where = source
    negative = where < 0
    if np.any(negative):
        if not copied:
            where = where.copy()
        where[negative] += length
    return where, bool(np.any(where >= length))


@pytest.fixture
def implementation(prepared_implementation, monkeypatch):
    namespace, buffer, events, current = prepared_implementation

    def get(self):
        events.append(("get", self.size))
        return np.asarray(self).copy()

    monkeypatch.setattr(buffer, "get", get, raising=False)
    monkeypatch.setattr(
        namespace["cp"],
        "empty_like",
        lambda source: np.empty_like(source).view(buffer),
        raising=False,
    )

    monkeypatch.setattr(
        namespace["cp"],
        "ascontiguousarray",
        lambda source: np.ascontiguousarray(source).view(buffer),
        raising=False,
    )
    original_adapter = namespace["make_op_adapter"]

    def contiguous_adapter(operation):
        # Model CCCL's captured-state restriction, absent from the older host
        # emulation. This must reject a zero/negative/stepped-stride proxy.
        for cell in getattr(operation, "__closure__", ()):
            value = cell.cell_contents
            if isinstance(value, namespace["_State"]) and value.size > 1:
                interface = value.__cuda_array_interface__
                assert interface["strides"] in (None, (8,)), (
                    "non-contiguous captured state"
                )
        return original_adapter(operation)

    namespace["make_op_adapter"] = contiguous_adapter

    def make_reduce(**kwargs):
        events.append(("prepare_reduce",))

        def run(*, temp_storage, **kwargs):
            if temp_storage is None:
                events.append(("workspace_query",))
                return 64
            value = np.int64(kwargs["h_init"])
            for i in range(kwargs["num_items"]):
                value = kwargs["op"](value, np.int64(i))
            kwargs["d_out"][0] = value

        return run

    namespace["cp"].uint8 = np.uint8
    namespace.update(
        make_reduce_into=make_reduce,
        _native_lock=namespace["_setup_lock"],
    )
    # Import the actual module, including its initialization, against host
    # compute/state doubles. Callback execution still uses the real functions.
    dependencies = {
        "cuda": {"__path__": []},
        "cuda.compute": {
            "__path__": [],
            **{
                name: namespace[name]
                for name in (
                    "CountingIterator",
                    "DiscardIterator",
                    "make_reduce_into",
                    "make_unary_transform",
                )
            },
        },
        "cuda.compute.op": {"make_op_adapter": contiguous_adapter},
        "awkward._connect.cuda._regular_prepared": {
            "_setup_lock": namespace["_native_lock"],
            "_State": namespace["_State"],
        },
        "awkward._connect.cuda._regulararray": {"_Stream": namespace["_Stream"]},
    }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    from awkward._nplikes.cupy import Cupy

    monkeypatch.setattr(
        Cupy,
        "instance",
        classmethod(lambda cls: SimpleNamespace(_module=namespace["cp"])),
    )
    name = "awkward._connect.cuda._regular_carry_validation"
    path = Path(ak.__file__).parent / "_connect/cuda/_regular_carry_validation.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module.__dict__, buffer, events, current


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("length", [0, 4, 100])
@pytest.mark.parametrize(
    "values",
    [
        [],
        [0, 1, 3],
        [-1, 0, -4],
        [-9, -8, -1],
        [-1, 4, 0],
        list(range(65)),
        [-1] * 4097,
    ],
)
def test_flags_normalization_and_mutation_match_eager(
    implementation, copied, length, values
):
    namespace, buffer, events, _ = implementation
    source = np.array(values, dtype=np.int64).view(buffer)
    old_input = source.copy()
    expected, invalid = eager(old_input, length, copied)
    result, actual_invalid = namespace["validate_carry"](source, length, copied)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(source, old_input)
    assert actual_invalid == invalid
    assert (result is source) == (copied or not np.any(np.array(values) < 0))
    assert sum(event[0] == "get" for event in events) == (1 if values else 0)
    if values:
        setup = namespace["_setup"](0, 1, 11)
        assert (
            setup.source.data_ptr()
            == setup.status.data_ptr()
            == setup.output.data_ptr()
            == 0
        )


def test_associative_normalization_of_flags(implementation):
    namespace, buffer, _, _ = implementation
    setup = namespace["_setup"](0, 1, 11)
    setup.length.fill(4)
    source = np.array([0, -1, 4, -8], dtype=np.int64).view(buffer)
    setup.source.bind(source)
    try:
        op = setup.reduce_op
        for a, b, c in itertools.product((-4, -3, -2, -1, 0, 1, 2, 3), repeat=3):
            assert op(op(a, b), c) == op(a, op(b, c))
    finally:
        setup.source.clear()


def test_zero_stride_copied_input_is_normalized_once(implementation):
    namespace, buffer, _, _ = implementation
    base = np.array([-9], dtype=np.int64)
    source = np.lib.stride_tricks.as_strided(base, shape=(8,), strides=(0,)).view(
        buffer
    )
    result, invalid = namespace["validate_carry"](source, 4, True)
    assert not invalid
    assert result is source
    np.testing.assert_array_equal(source, [-5] * 8)
    assert base[0] == -5


def test_workspace_and_factory_reuse_across_lengths_and_streams(implementation):
    namespace, buffer, events, current = implementation
    for ptr in (11, 22, 11):
        current[0] = ptr
        for count in (3, 65, 3, 65):
            source = np.arange(count, dtype=np.int64).view(buffer)
            namespace["validate_carry"](source, 100, False)
    assert sum(event[0] == "prepare_reduce" for event in events) == 2
    assert sum(event[0] == "workspace_query" for event in events) == 2
    assert sum(event[0] == "fill" for event in events) == 2


def test_workspace_size_cache_evicts_oldest_and_requeries(implementation):
    namespace, buffer, events, _ = implementation
    setup = namespace["_setup"](0, 1, 11)
    for count in range(65, 98):
        source = np.arange(count, dtype=np.int64).view(buffer)
        result, invalid = namespace["validate_carry"](source, 100, False)
        assert result is source
        assert not invalid
        assert len(setup.workspace_sizes) <= 32
    assert list(setup.workspace_sizes) == list(range(66, 98))
    # Revisiting an evicted size must query storage again, while retaining the
    # prepared reducer. A cache hit must not issue another workspace query.
    source = np.arange(65, dtype=np.int64).view(buffer)
    for _ in range(2):
        result, invalid = namespace["validate_carry"](source, 100, False)
        assert result is source
        assert not invalid
    assert list(setup.workspace_sizes) == [*range(67, 98), 65]
    assert sum(event[0] == "prepare_reduce" for event in events) == 1
    assert sum(event[0] == "workspace_query" for event in events) == 34


@pytest.mark.parametrize("stage", ["small", "normalize", "reduce"])
def test_submission_failure_clears_bindings_and_allows_retry(
    implementation, monkeypatch, stage
):
    namespace, buffer, events, _ = implementation
    setup = namespace["_setup"](0, 1, 11)
    source = np.full(65 if stage == "reduce" else 3, -1, dtype=np.int64).view(buffer)
    original = source.copy()

    def fail(*args, **kwargs):
        raise RuntimeError("submission failed")

    with monkeypatch.context() as patch:
        if stage == "reduce":
            namespace["validate_carry"](source, 4, False)
            patch.setattr(setup, "reducer", fail)
        else:
            original_transform = setup.transform

            def transform(name, operation, count):
                if name == stage:
                    fail()
                return original_transform(name, operation, count)

            patch.setattr(setup, "transform", transform)
        with pytest.raises(RuntimeError, match="submission failed"):
            namespace["validate_carry"](source, 4, False)
    assert setup.last_length is None
    assert all(
        state.data_ptr() == 0 for state in (setup.source, setup.status, setup.output)
    )
    np.testing.assert_array_equal(source, original)
    fills = sum(event[0] == "fill" for event in events)
    result, invalid = namespace["validate_carry"](source, 4, False)
    assert not invalid
    np.testing.assert_array_equal(result, 3)
    np.testing.assert_array_equal(source, original)
    assert sum(event[0] == "fill" for event in events) == fills + 1


def test_virtual_materialization_precedes_parameter_binding(implementation):
    namespace, buffer, _, _ = implementation
    source = np.array([-1, 0], dtype=np.int64).view(buffer)
    marker = object()

    def materialize(value):
        if value is marker:
            # This reentrant call deliberately changes the cached row count.
            namespace["validate_carry"](source, 100, False)
            return (source,)
        return (value,)

    namespace["maybe_materialize"] = materialize
    result, invalid = namespace["validate_carry"](marker, 4, False)
    assert not invalid
    np.testing.assert_array_equal(result, [3, 0])


def test_status_read_occurs_outside_native_submission_lock(implementation, monkeypatch):
    namespace, buffer, _, _ = implementation
    original = buffer.get

    def observe(self):
        assert not namespace["_native_lock"]._is_owned()
        return original(self)

    monkeypatch.setattr(buffer, "get", observe)
    for count in (3, 65):
        source = np.full(count, -1, dtype=np.int64).view(buffer)
        result, bad = namespace["validate_carry"](source, 4, False)
        assert not bad
        np.testing.assert_array_equal(result, 3)


def test_failed_status_read_clears_bindings_and_reinitializes_length(
    implementation, monkeypatch
):
    namespace, buffer, events, _ = implementation
    original = buffer.get
    source = np.array([0, -1], dtype=np.int64).view(buffer)

    def fail(self):
        raise RuntimeError("read failed")

    with monkeypatch.context() as patch:
        patch.setattr(buffer, "get", fail)
        with pytest.raises(RuntimeError, match="read failed"):
            namespace["validate_carry"](source, 4, False)
    setup = namespace["_setup"](0, 1, 11)
    assert setup.last_length is None
    assert all(
        state.data_ptr() == 0 for state in (setup.source, setup.output, setup.status)
    )
    assert buffer.get is original
    result, bad = namespace["validate_carry"](source, 4, False)
    assert not bad
    np.testing.assert_array_equal(result, [0, 3])
    assert sum(event[0] == "fill" for event in events) == 2


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("step", [2, -1])
@pytest.mark.parametrize("repeats", [2, 40])
@pytest.mark.parametrize("values", [[0, 1, 2, 3], [-1, 0, -4, 4]])
def test_strided_snapshot_preserves_identity_and_mutation(
    implementation, copied, step, repeats, values
):
    namespace, buffer, _, _ = implementation
    base = np.array(values * repeats, dtype=np.int64).view(buffer)
    expected_base = np.array(values * repeats, dtype=np.int64)
    source = base[::step]
    expected_source = expected_base[::step]
    expected, bad = eager(expected_source, 4, copied)
    result, invalid = namespace["validate_carry"](source, 4, copied)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(base, expected_base)
    assert invalid == bad
    assert (result is source) == (copied or not np.any(np.array(values) < 0))


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("values", [[], [0, 2], [-1, 0], [-9, -8, 0], [-1, 3], [3]])
def test_generic_backend_validation_matches_eager(values, copied):
    from awkward._backends.numpy import NumpyBackend

    source = np.array(values, dtype=np.int64)
    expected_source = source.copy()
    expected, expected_invalid = eager(expected_source, 3, copied)
    result, invalid = NumpyBackend.instance().validate_carry(source, 3, copied)
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(source, expected_source)
    assert invalid == expected_invalid
    assert (result is source) == (copied or not np.any(np.array(values) < 0))


def test_typetracer_backend_validation_does_not_inspect_data(monkeypatch):
    from awkward._backends.typetracer import TypeTracerBackend
    from awkward._nplikes.shape import unknown_length

    backend = TypeTracerBackend.instance()
    source = ak.index.Index64.empty(unknown_length, backend.nplike).data

    def forbidden(*args, **kwargs):
        raise AssertionError("typetracer validation must not reduce index values")

    monkeypatch.setattr(type(backend.nplike), "any", forbidden)
    result, invalid = backend.validate_carry(source, unknown_length, False)
    assert result is source
    assert not invalid


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("copied", [False, True])
def test_cuda_backend_validation_delegates_lazily(monkeypatch, copied):
    import sys
    from types import ModuleType

    from awkward._backends.cupy import CupyBackend

    module = ModuleType("awkward._connect.cuda._regular_carry_validation")
    calls = []
    source = np.array([-1, 0], dtype=np.int64)
    result = (np.array([2, 0], dtype=np.int64), False)

    def validate(where, length, allowed_copy):
        calls.append((where, length, allowed_copy))
        return result

    module.validate_carry = validate
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # No CuPy allocation/initialization is needed to test this delegation.
    backend = object.__new__(CupyBackend)
    assert backend.validate_carry(source, 3, copied) is result
    assert len(calls) == 1
    assert calls[0][0] is source
    assert calls[0][1:] == (3, copied)


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64])
@pytest.mark.parametrize("invalid", [False, True])
def test_generic_backend_carry_preserves_normalization_and_copy(copied, dtype, invalid):
    source = np.array([-1, 3 if invalid else 0], dtype=dtype)
    original = source.copy()
    layout = ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(6)), 2)
    allow_lazy = "copied" if copied else False
    if invalid:
        with pytest.raises(IndexError):
            layout._carry(ak.index.Index(source), allow_lazy)
    else:
        result = layout._carry(ak.index.Index(source), allow_lazy)
        assert result.to_list() == [[4, 5], [0, 1]]
    expected = original.copy()
    if copied and dtype is np.int64:
        expected[0] = 2
    np.testing.assert_array_equal(source, expected)


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("invalid", [False, True])
def test_regular_carry_dispatches_validation_through_backend(monkeypatch, invalid):
    from awkward._backends.numpy import NumpyBackend

    calls = []
    normalized = np.array([2, 0], dtype=np.int64)

    def validate(self, source, length, copied):
        calls.append((source.copy(), length, copied))
        return normalized, invalid

    monkeypatch.setattr(NumpyBackend, "validate_carry", validate)
    layout = ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(6)), 2)
    source = np.array([-1, 0], dtype=np.int64)
    if invalid:

        def forbidden(*args, **kwargs):
            raise AssertionError("invalid carry must be rejected before gathering")

        monkeypatch.setattr(ak.contents.NumpyArray, "_carry", forbidden)
        with pytest.raises(IndexError):
            layout._carry(ak.index.Index64(source), False)
    else:
        assert layout._carry(ak.index.Index64(source), False).to_list() == [
            [4, 5],
            [0, 1],
        ]
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0][0], source)
    assert calls[0][1:] == (3, False)


def test_typetracer_carry_retains_generic_path():
    from awkward._nplikes.shape import unknown_length

    layout = ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(6)), 2)
    tracer = layout.to_typetracer(forget_length=True)
    carry = ak.index.Index64.empty(unknown_length, tracer.backend.nplike)
    result = tracer._carry(carry, False)
    assert result.form == layout.form
    assert result.length is unknown_length
