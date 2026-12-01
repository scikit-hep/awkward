# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import ast
import importlib.util
import itertools
from pathlib import Path
from threading import RLock

import numpy as np
import pytest

import awkward as ak

spec = importlib.util.spec_from_file_location(
    "carry_prepared_contract", Path(__file__).with_name("test_4485_regular_prepared.py")
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
prepared_implementation = contract.implementation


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
        _cache_lock=RLock(),
        _native_lock=namespace["_setup_lock"],
        maybe_materialize=lambda *args: args,
    )
    path = Path(ak.__file__).parent / "_connect/cuda/_regular_carry_validation.py"
    tree = ast.parse(path.read_text())
    body = [
        node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    ]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace, buffer, events, current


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


def test_diagnostic_ast_preserves_two_check_semantics(monkeypatch):
    import cProfile
    import pstats
    import subprocess

    from awkward.contents import regulararray

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "carry_validation_benchmark",
        root / "studies/regular_carry_validation/compare.py",
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    source = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "show",
            f"{driver.BASE}:src/awkward/contents/regulararray.py",
        ],
        text=True,
    )
    monkeypatch.setattr(
        regulararray.RegularArray, "_carry", regulararray.RegularArray._carry
    )
    driver.restore(regulararray, source, True)
    owner = ak.contents.RegularArray(ak.contents.NumpyArray(np.arange(32)), 8)
    profile = cProfile.Profile()
    profile.enable()
    result = owner._carry(ak.index.Index64(np.array([-1, 0], dtype=np.int64)), True)
    profile.disable()
    assert ak.to_list(result) == [list(range(24, 32)), list(range(8))]
    rows = {
        name: values[1]
        for (_, _, name), values in pstats.Stats(profile).stats.items()
        if name in ("_negative_any", "_bounds_any")
    }
    assert rows == {"_negative_any": 1, "_bounds_any": 1}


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


def test_diagnostic_worker_reads_real_pstats_path(tmp_path, monkeypatch):
    import cProfile
    import json
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "carry_diagnostic_reader", root / "studies/regular_carry_validation/compare.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    output = tmp_path / "0-eager.json"
    key = "public:probe"

    def _negative_any(thunk):
        return bool(thunk())

    def fake_worker(args, configure):
        def invoke():
            for _ in range(args.samples):
                _negative_any(lambda: False)

        profile = cProfile.Profile()
        profile.runcall(invoke)
        profile.dump_stats(str(tmp_path / "0-eager-public-probe.pstats"))
        args.output.write_text(json.dumps({"cases": {key: {}}}))

    monkeypatch.setattr(
        driver, "load_worker", lambda: SimpleNamespace(worker=fake_worker)
    )
    driver.worker(
        SimpleNamespace(
            variant="eager", diagnostics=True, source=root, output=output, samples=2
        )
    )
    data = json.loads(output.read_text())
    assert data["validation_variant"] == "eager"
    rows = data["cases"][key]["validation_phases"]
    assert len(rows) == 1
    assert rows[0]["function"].endswith(":_negative_any")
    assert rows[0]["calls_per_op"] == 1
    assert rows[0]["callers"]
