# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import operator

import numpy as np
import pytest

import awkward as ak

numba = pytest.importorskip("numba")
ak.numba.register_and_check()

# The fixture temporarily changes Numba's process-wide compiler configuration.
pytestmark = pytest.mark.thread_unsafe


@pytest.fixture(autouse=True)
def report_compiled_coverage(monkeypatch):
    # Python's tracer cannot see overload bodies executed as native code. Let
    # Numba report lowered source lines when coverage is active.
    from numba.core import config

    if hasattr(config, "JIT_COVERAGE"):
        monkeypatch.setattr(config, "JIT_COVERAGE", True)


UNARY = [operator.pos, operator.neg, operator.invert]
ARITHMETIC = [
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    operator.floordiv,
    operator.mod,
    operator.pow,
]
COMPARISON = [
    operator.eq,
    operator.ne,
    operator.lt,
    operator.le,
    operator.gt,
    operator.ge,
]
BITWISE = [
    operator.lshift,
    operator.rshift,
    operator.and_,
    operator.or_,
    operator.xor,
]


def assert_same(actual, expected):
    assert isinstance(actual, np.ndarray)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_covers_numba_array_operators():
    from numba.core.typing import npydecl

    assert set(UNARY) == set(npydecl.NumpyRulesUnaryArrayOperator._op_map)
    assert {*ARITHMETIC, *COMPARISON, *BITWISE} == set(
        npydecl.NumpyRulesArrayOperator._op_map
    )


@pytest.mark.parametrize("no_rewrites", [False, True])
@pytest.mark.parametrize("function", UNARY)
def test_unary(function, no_rewrites):
    @numba.njit(no_rewrites=no_rewrites)
    def evaluate(a):
        return function(a)

    values = np.array([1, 2, 3])
    assert_same(evaluate(ak.Array(values)), evaluate(values))


@pytest.mark.parametrize("no_rewrites", [False, True])
@pytest.mark.parametrize(
    "kind", ["both", "scalar_right", "scalar_left", "numpy_right", "numpy_left"]
)
@pytest.mark.parametrize("function", [*ARITHMETIC, *COMPARISON, *BITWISE])
def test_binary(function, kind, no_rewrites):
    @numba.njit(no_rewrites=no_rewrites)
    def evaluate(a, b):
        return function(a, b)

    left, right = np.array([5, 2, 3]), np.array([1, 2, 4])
    a, b = ak.Array(left), ak.Array(right)
    if kind == "scalar_right":
        b = right = 2
    elif kind == "scalar_left":
        a = left = 2
    elif kind == "numpy_right":
        b = right
    elif kind == "numpy_left":
        a = left
    assert_same(evaluate(a, b), evaluate(left, right))


@pytest.mark.parametrize(
    "dtype",
    [np.bool_, np.int8, np.uint8, np.uint64, np.float32, np.float64, np.complex64],
)
@pytest.mark.parametrize("scalar", [2, 2.5])
def test_dtypes(dtype, scalar):
    @numba.njit
    def evaluate(a):
        return a * scalar, a + a, a == a

    values = np.array([0, 1, 3], dtype=dtype)
    for actual, expected in zip(
        evaluate(ak.Array(values)), evaluate(values), strict=True
    ):
        assert_same(actual, expected)


def test_datetime():
    @numba.njit
    def evaluate(a, b):
        return a < b, a == b

    a = np.array(["2020-01-01", "2021-01-01", "NaT"], dtype="datetime64[s]")
    b = np.array(["2020-06-01", "2021-01-01", "2020-06-01"], dtype="datetime64[s]")
    less, equal = evaluate(ak.Array(a), ak.Array(b))
    assert_same(less, a < b)
    assert_same(equal, a == b)


@pytest.mark.parametrize("parallel", [False, True])
def test_fused_expression(parallel):
    @numba.njit(parallel=parallel)
    def evaluate(a, b):
        return -(a * 2 + np.sin(b)) / (b - 0.5) > a**2 - 3 * b

    a = np.array([1.0, -2.0, 3.0])
    b = np.array([4.0, 9.0, -16.0])
    assert_same(evaluate(ak.Array(a), ak.Array(b)), evaluate(a, b))


def test_reduce_comparison():
    @numba.njit
    def evaluate(a):
        return np.sum((a > 1) & (a < 4))

    assert evaluate(ak.Array([1, 2, 3, 4])) == 2


def test_subarrays_in_loop():
    @numba.njit
    def evaluate(array):
        total = 0.0
        for sublist in array:
            total += np.sum(sublist * sublist)
        return total, array[2][1:] + 1

    total, shifted = evaluate(ak.Array([[1.0, 2.0], [], [3.0, 4.0, 5.0]]))
    assert total == 55.0
    assert shifted.tolist() == [5.0, 6.0]


def test_optional_scalar():
    @numba.njit
    def evaluate(a, use_scalar):
        scalar = 2 if use_scalar else None
        return a + scalar

    assert evaluate(ak.Array([1, 2, 3]), True).tolist() == [3, 4, 5]


def test_empty_and_broadcasting():
    @numba.njit
    def evaluate(a, b):
        return a + b

    empty = np.array([], dtype=np.float64)
    assert evaluate(ak.Array(empty), 1.0).shape == (0,)
    matrix = np.arange(6.0).reshape(2, 3)
    values = np.array([1.0, 2.0, 3.0])
    assert_same(evaluate(ak.Array(values), matrix), values + matrix)
    with pytest.raises(ValueError):
        evaluate(ak.Array(values), np.zeros(4))


def test_input_is_not_modified():
    @numba.njit
    def evaluate(a):
        out = a + 0
        out[0] = 100
        return out

    array = ak.Array([1, 2, 3])
    assert evaluate(array).tolist() == [100, 2, 3]
    assert array.to_list() == [1, 2, 3]


@pytest.mark.parametrize("data", [[[1], [2]], [1, None], ["a", "b"], [{"x": 1}]])
@pytest.mark.parametrize("function", [operator.add, operator.gt])
def test_unsupported_layouts(data, function):
    @numba.njit
    def evaluate(a, b):
        return function(a, b)

    flat = ak.Array([1, 2])
    for args in [(data, 1), (data, flat), (flat, data)]:
        with pytest.raises(numba.core.errors.TypingError):
            evaluate(*(ak.Array(arg) if arg is data else arg for arg in args))


def test_inplace_is_rejected():
    # Like outside of Numba, where Awkward Arrays cannot be modified in place.
    @numba.njit
    def evaluate(a):
        a += 1
        return a

    with pytest.raises(numba.core.errors.TypingError):
        evaluate(ak.Array([1, 2, 3]))


def test_record_behavior_with_view():
    # Operators between a record and a flat view still belong to the behavior.
    behavior = {}

    def typer(binop, left, right):
        return numba.float64(left, right)

    def lower(context, builder, sig, args):
        return context.get_constant(numba.float64, 123.0)

    for function in (operator.add, operator.eq):
        behavior["__numba_typer__", "Dummy", function, "Dummy"] = typer
        behavior["__numba_lower__", "Dummy", function, "Dummy"] = lower

    array = ak.Array([{"x": [1, 2]}], with_name="Dummy", behavior=behavior)

    @numba.njit
    def evaluate(a):
        return a[0] + a[0], a[0].x + 1

    dummy, shifted = evaluate(array)
    assert dummy == 123.0
    assert shifted.tolist() == [2, 3]


def test_other_extension_keeps_its_operator():
    from awkward._connect.numba.arrayview import ArrayViewType

    class Shift:
        pass

    class ShiftType(numba.types.Opaque):
        pass

    shift_type = ShiftType(name="Shift")

    @numba.extending.typeof_impl.register(Shift)
    def typeof_shift(obj, c):
        return shift_type

    numba.extending.register_model(ShiftType)(numba.extending.models.OpaqueModel)

    @numba.extending.unbox(ShiftType)
    def unbox_shift(typ, obj, c):
        return numba.extending.NativeValue(c.context.get_dummy_value())

    @numba.extending.overload(operator.add)
    def overload_add(a, b):
        if isinstance(a, ArrayViewType) and isinstance(b, ShiftType):

            def impl(a, b):
                return len(a) + 1000

            return impl

    @numba.njit
    def evaluate(a, b):
        return a + b

    assert evaluate(ak.Array([1, 2, 3]), Shift()) == 1003
