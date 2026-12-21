# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.full_like`.

The module follows the template described in the package docstring.
"""

import warnings
from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import util


class Kwargs(TypedDict, total=False):
    """Options for `ak.full_like`."""

    dtype: np.dtype | None
    including_unknown: bool
    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


DEFAULTS = Kwargs(
    dtype=None, including_unknown=False, highlevel=True, behavior=None, attrs=None
)


class RelatedKwargs(TypedDict, total=False):
    """Options drawn together: `behavior` and `attrs` depend on `highlevel`."""

    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


def test_kwargs_match_signature() -> None:
    """Assert the option declarations agree with `ak.full_like`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.full_like,
        data_param_names={"array", "fill_value"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.full_like` on `array`.

    Every option is optional in the drawn dict, so the defaults are
    exercised as well; whether each option appears is drawn separately
    from its value. `behavior` and `attrs` affect only a high-level
    output, so they are drawn only when `highlevel` is not `False`.
    Only `None` and an empty `dict` are drawn for `behavior` (a
    mapping from names to classes) and `attrs`.
    `dtype` is drawn from `_DTYPES`.
    """

    @st.composite
    def _st_related_kwargs(draw: st.DrawFn) -> RelatedKwargs:
        """Strategy for `highlevel` and the options that depend on it."""
        ret = RelatedKwargs()
        if draw(st.booleans()):
            ret["highlevel"] = draw(st.booleans())

        if ret.get("highlevel", DEFAULTS["highlevel"]) is not False:
            if draw(st.booleans()):
                # TODO: generate non-empty `behavior`. An entry is
                # inert unless its key matches a lookup for the drawn
                # array; a matching entry could change what raises,
                # so `_should_not_raise` would then have to model the
                # drawn entries.
                ret["behavior"] = draw(st_ak.misc.none_or(st.builds(dict)))
            if draw(st.booleans()):
                # TODO: generate non-empty `attrs`. Any value is inert
                # except under the reserved `__named_axis__` key
                # (`awkward._namedaxis.NAMED_AXIS_KEY`), which holds
                # the named-axis mapping: generate that key only with
                # a valid mapping, or not at all.
                ret["attrs"] = draw(st_ak.misc.none_or(st.builds(dict)))
        return ret

    related = draw(_st_related_kwargs())

    optional_independent = draw(
        st.fixed_dictionaries(
            {},
            optional={
                "dtype": st_ak.misc.none_or(st.sampled_from(_DTYPES)),
                "including_unknown": st.booleans(),
            },
        )
    )

    return cast(Kwargs, {**related, **optional_independent})


_DTYPES = [
    np.dtype(name)
    for name in (
        "bool",
        "int8",
        "uint16",
        "int64",
        "float32",
        "float64",
        "complex128",
        "datetime64[s]",
        "timedelta64[ms]",
    )
]


def st_fill_value() -> st.SearchStrategy[Any]:
    """Strategy for the argument `fill_value` of `ak.full_like`.

    Draws a scalar: a boolean, an integer, a float, or a string.
    """
    # TODO: draw arrays as `fill_value`; an array must broadcast
    # against the array to fill.
    return st.one_of(
        st.booleans(),
        st.integers(min_value=-(2**63), max_value=2**63 - 1),
        st.floats(),
        st.text(max_size=3),
    )


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.full_like` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    fill_value = data.draw(st_fill_value(), label="fill_value")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, fill_value, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    # NumPy warns on values it cannot represent in the result (e.g., an
    # overflow), and pytest's `filterwarnings` setting turns warnings into
    # failures; these warnings come from the drawn values, not from a
    # failure of `ak.full_like`.
    with np.errstate(all="ignore"):
        ak.full_like(a, fill_value, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, fill_value: Any, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. Of the options, only `dtype` decides.

    The rules, written against `ak.full_like`'s error paths:

    - A union with a categorical node under it (see
      `_union_over_categorical`): never `True`. Rebuilding the union
      merges its contents, and merging raises `NotImplementedError`
      ("merging categorical arrays is currently not implemented").
    - A string or a bytestring with a `dtype`: never `True`.
      `ak.full_like` converts the text of `fill_value` to the `dtype`;
      deciding which texts convert is left out.
    - With a `dtype`, a value that `ak.full_like` cannot convert to it
      up front (see `_converts`): never `True`, whatever the leaves.
    - A value that NumPy cannot fill a leaf with, in the leaf's dtype
      or the `dtype` (see `_fills`): never `True`.
      NumPy raises, e.g., `ValueError` ("could not convert string to
      float") or `OverflowError`.
    - Any other form: always `True`.
    """
    if _union_over_categorical(form):
        return False
    dtype = kwargs.get("dtype", DEFAULTS["dtype"])
    if dtype is not None and not _converts(fill_value, dtype):
        return False
    if dtype is not None and _has_string(form):
        return False
    for node in _forms(form):
        if node.is_numpy:
            target = dtype if dtype is not None else np.dtype(node.primitive)
            if not _fills(fill_value, target):
                return False
    return True


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    return False


def _converts(value: Any, dtype: np.dtype) -> bool:
    """Return `True` if `ak.full_like` converts `value` to `dtype` up front.

    With a `dtype`, `ak.full_like` converts the value with
    `asarray([value], dtype=dtype)` before it fills anything, which
    raises where `_fills` succeeds (e.g., `128.0` for `int8`).
    """
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            np.asarray([value], dtype=dtype)
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _fills(value: Any, dtype: np.dtype) -> bool:
    """Return `True` if NumPy fills an array of `dtype` with `value`."""
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            np.full((), value, dtype=dtype)
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _forms(form: ak.forms.Form) -> list[ak.forms.Form]:
    """Return every node of the form."""
    out = []
    stack = [form]
    while stack:
        node = stack.pop()
        out.append(node)
        if node.is_record or node.is_union:
            stack.extend(node.contents)
        elif not (node.is_numpy or node.is_unknown):
            stack.append(node.content)
    return out


def _has_string(form: ak.forms.Form) -> bool:
    """Return `True` if the form has a string or a bytestring."""
    return any(
        node.parameter("__array__") in ("string", "bytestring") for node in _forms(form)
    )


def _union_over_categorical(form: ak.forms.Form) -> bool:
    """Return `True` if a union has a categorical node under it."""
    return any(
        node.is_union
        and any(
            sub.parameter("__array__") == "categorical"
            for content in node.contents
            for sub in _forms(content)
        )
        for node in _forms(form)
    )
