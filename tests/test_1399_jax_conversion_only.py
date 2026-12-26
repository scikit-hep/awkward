# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import pickle
import subprocess
import sys
from contextlib import contextmanager

import numpy as np
import pytest

import awkward as ak

pytestmark = pytest.mark.thread_unsafe


@pytest.fixture
def jax():
    return pytest.importorskip("jax")


@contextmanager
def jax_x64(jax, enabled):
    previous = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", enabled)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("regulararray", [False, True])
@pytest.mark.parametrize("shape", [(6,), (2, 3), (2, 0), (0, 3), (2, 0, 3)])
@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.float16,
        np.float32,
        np.complex64,
    ],
)
def test_dense_roundtrip_without_registration(jax, dtype, shape, regulararray):
    data = np.arange(np.prod(shape), dtype=np.int32).reshape(shape).astype(dtype)
    source = jax.numpy.asarray(data)
    result = ak.from_jax(source, regulararray=regulararray)
    assert ak.backend(result) == "cpu"
    restored = ak.to_jax(result)
    assert isinstance(restored, jax.Array)
    assert restored.shape == shape
    assert restored.dtype == source.dtype
    np.testing.assert_array_equal(np.asarray(restored), data)
    assert not hasattr(ak, "jax")


def test_64_bit_roundtrip_when_enabled(jax):
    with jax_x64(jax, True):
        for dtype in (np.int64, np.uint64, np.float64, np.complex128):
            data = np.array([1, 2, 3], dtype=dtype)
            result = ak.to_jax(ak.from_jax(jax.numpy.asarray(data)))
            assert result.dtype == data.dtype
            np.testing.assert_array_equal(np.asarray(result), data)


def test_configuration_is_not_changed(jax):
    with jax_x64(jax, False):
        before = dict(jax.config.values)
        result = ak.to_jax(ak.Array(np.array([1, 2], dtype=np.int64)))
        assert result.dtype == np.dtype(np.int32)
        assert ak.backend(ak.from_jax(result)) == "cpu"
        assert jax.config.values == before


def test_from_jax_options(jax):
    source = jax.numpy.arange(6).reshape(2, 3)
    result = ak.from_jax(
        source, regulararray=True, behavior={"custom": "value"}, attrs={"source": "jax"}
    )
    assert result.behavior == {"custom": "value"}
    assert result.attrs == {"source": "jax"}
    assert result.layout.is_regular
    layout = ak.from_jax(source, highlevel=False)
    assert layout.is_numpy and layout.shape == (2, 3)
    assert layout.backend.name == "cpu"


def test_scalars_and_invalid_input(jax):
    assert np.asarray(ak.to_jax(3)).shape == ()
    scalar = jax.numpy.asarray(3)
    with pytest.raises(TypeError, match="scalar"):
        ak.from_jax(scalar)
    assert ak.from_jax(scalar, primitive_policy="promote").to_list() == [3]
    with pytest.raises(TypeError, match="requires a JAX array"):
        ak.from_jax(np.arange(3))


def test_jax_input_is_converted_to_cpu(jax):
    data = jax.numpy.arange(6).reshape(2, 3)
    assert ak.backend(data) is None
    assert ak.Array(data).to_list() == [[0, 1, 2], [3, 4, 5]]
    assert ak.backend(ak.Array(data)) == "cpu"
    assert ak.contents.NumpyArray(data).backend.name == "cpu"


@pytest.mark.parametrize("data", [[[1], [2, 3]], [1, None], [{"x": 1}]])
def test_non_dense_values_still_rejected(jax, data):
    with pytest.raises((TypeError, ValueError)):
        ak.to_jax(ak.Array(data))


def test_from_jax_rejects_tracers(jax):
    with pytest.raises(TypeError, match="concrete JAX array"):
        jax.jit(ak.from_jax)(jax.numpy.arange(3))
    with pytest.raises(TypeError, match="concrete JAX array"):
        jax.grad(lambda value: ak.sum(ak.from_jax(value)))(jax.numpy.ones(3))


def test_layouts_are_not_jax_pytrees(jax):
    array = ak.Array([1, 2, 3])
    leaves = jax.tree_util.tree_leaves(array)
    assert len(leaves) == 1 and leaves[0] is array


@pytest.mark.parametrize(
    "operation",
    [lambda: ak.to_backend([1, 2], "jax"), lambda: ak.Array([1, 2], backend="jax")],
)
def test_jax_backend_removed(operation):
    with pytest.raises(ValueError, match="No such backend 'jax'"):
        operation()


def test_import_and_cpu_use_without_jax():
    code = """
import sys
from importlib.abc import MetaPathFinder
class NoJax(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("JAX unavailable", name=fullname)
sys.meta_path.insert(0, NoJax())
import awkward as ak
assert "jax" not in sys.modules
assert not hasattr(ak, "jax")
assert (ak.Array([1, 2]) + 1).to_list() == [2, 3]
for operation in (lambda: ak.to_jax([1, 2]), lambda: ak.from_jax(None)):
    try:
        operation()
    except ModuleNotFoundError as error:
        assert "install the 'jax' package" in str(error)
    else:
        raise AssertionError("optional dependency was not requested")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_jax_only_dtype_is_not_retained_as_backend_data(jax):
    source = jax.numpy.ones(3, dtype=jax.numpy.bfloat16)
    with pytest.raises(TypeError, match="dtype"):
        ak.from_jax(source)


def test_converted_arrays_use_ordinary_cpu_operations(jax):
    result = ak.from_jax(jax.numpy.array([[3, 1, 2], [6, 4, 5]]))
    assert ak.sort(result).to_list() == [[1, 2, 3], [4, 5, 6]]
    assert ak.sum(result, axis=-1).to_list() == [6, 15]
    assert (result + 1).to_list() == [[4, 2, 3], [7, 5, 6]]
    assert result[:, 1:].to_list() == [[1, 2], [4, 5]]


@pytest.mark.parametrize("module", ["jax", "jax.custom", "jaxlib", "jaxlib.custom"])
def test_module_name_does_not_identify_jax_array(jax, module):
    from awkward._connect.jax import is_jax_array

    impostor = type("NotAJaxArray", (), {"__module__": module})()
    assert not is_jax_array(impostor)


def test_real_jax_arrays_and_tracers_are_recognized(jax):
    from awkward._connect.jax import is_jax_array

    array = jax.numpy.arange(3, dtype=jax.numpy.float32)
    assert is_jax_array(array)
    assert not is_jax_array(np.arange(3))
    assert not is_jax_array([1, 2, 3])

    def traced(value):
        assert isinstance(value, jax.core.Tracer)
        assert is_jax_array(value)
        return value * 2

    np.testing.assert_array_equal(np.asarray(jax.jit(traced)(array)), [0, 2, 4])
    np.testing.assert_array_equal(
        np.asarray(jax.grad(lambda value: jax.numpy.sum(traced(value)))(array)),
        [2, 2, 2],
    )


def test_detection_without_loaded_jax_does_not_import(monkeypatch):
    from awkward._connect.jax import is_jax_array

    monkeypatch.delitem(sys.modules, "jax", raising=False)
    impostor = type("NotAJaxArray", (), {"__module__": "jaxlib.custom"})()
    assert not is_jax_array(impostor)
    assert not is_jax_array(np.arange(3))
    assert "jax" not in sys.modules


def test_detection_during_partial_jax_import(monkeypatch):
    from types import ModuleType

    from awkward._connect.jax import is_jax_array

    module = ModuleType("jax")
    monkeypatch.setitem(sys.modules, "jax", module)
    assert not is_jax_array(object())
    module.Array = type("Array", (), {})
    assert is_jax_array(module.Array())
    assert not is_jax_array(object())


@pytest.mark.parametrize("protocol", [4, pickle.HIGHEST_PROTOCOL])
def test_unpickle_jax_array_in_fresh_worker(jax, tmp_path, protocol):
    payload = tmp_path / "jax-array.pkl"
    with payload.open("wb") as stream:
        pickle.dump(jax.numpy.arange(6).reshape(2, 3), stream, protocol=protocol)

    code = """
import pickle
import sys

import awkward as ak
from awkward._connect.jax import is_jax_array

# The worker has not imported JAX before receiving its serialized input.
assert "jax" not in sys.modules
with open(sys.argv[1], "rb") as stream:
    array = pickle.load(stream)
assert "jax" in sys.modules
assert is_jax_array(array)

expected = [[0, 1, 2], [3, 4, 5]]
converted = ak.from_jax(array)
assert ak.backend(converted) == "cpu"
assert converted.to_list() == expected
assert ak.Array(array).to_list() == expected
"""
    subprocess.run([sys.executable, "-c", code, str(payload)], check=True, timeout=60)


@pytest.mark.parametrize("missing", ["jax", "jaxlib"])
def test_optional_jax_import_errors_in_process(monkeypatch, missing):
    import builtins

    from awkward._connect.jax import import_jax

    original = builtins.__import__
    failure = ModuleNotFoundError("missing dependency", name=missing)

    def importing(name, *args, **kwargs):
        if name == "jax":
            raise failure
        return original(name, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", importing)
        with pytest.raises(ModuleNotFoundError) as caught:
            import_jax()
    if missing == "jax":
        assert "install the 'jax' package" in str(caught.value)
        assert caught.value.__cause__ is failure
    else:
        assert caught.value is failure


def test_virtual_conversion_to_jax_materializes_once(jax):
    from awkward._nplikes.numpy import Numpy
    from awkward._nplikes.virtual import VirtualNDArray

    calls = []

    def generate():
        calls.append(True)
        return np.arange(3, dtype=np.int32)

    virtual = VirtualNDArray(Numpy.instance(), (3,), np.dtype(np.int32), generate)
    for _ in range(2):
        result = virtual.__jax_array__()
        assert isinstance(result, jax.Array)
        np.testing.assert_array_equal(result, [0, 1, 2])
    assert calls == [True]


def test_virtual_backend_rejects_unsupported_nplike():
    from awkward._backends.dispatch import backend_of_obj
    from awkward._nplikes.numpy import Numpy
    from awkward._nplikes.virtual import VirtualNDArray

    virtual = VirtualNDArray(
        Numpy.instance(), (0,), np.dtype(np.int64), lambda: np.empty(0, dtype=np.int64)
    )
    from types import SimpleNamespace

    virtual._nplike = SimpleNamespace(supports_virtual_arrays=True)
    with pytest.raises(TypeError, match="does not support virtual arrays"):
        backend_of_obj(virtual)


def test_jax_error_summary_is_bounded(jax):
    from awkward._errors import ErrorContext

    summary = ErrorContext().format_argument(16, jax.numpy.arange(3))
    assert "..." in summary


@pytest.mark.parametrize("nested", [False, True])
def test_boolean_slice_with_noncanonical_missing_index(nested):
    option = ak.contents.IndexedOptionArray(
        ak.index.Index64(np.array([0, -2, 1, 2], dtype=np.int64)),
        ak.contents.NumpyArray(np.array([True, False, True])),
    )
    if nested:
        mask = ak.Array(
            ak.contents.ListOffsetArray(
                ak.index.Index64(np.array([0, 4], dtype=np.int64)), option
            )
        )
        array = ak.Array([[10, 20, 30, 40]])
        expected = [[10, None, 40]]
    else:
        mask = ak.Array(option)
        array = ak.Array([10, 20, 30, 40])
        expected = [10, None, 40]
    assert array[mask].to_list() == expected
    assert mask.to_list() == (
        [[True, None, False, True]] if nested else [True, None, False, True]
    )
