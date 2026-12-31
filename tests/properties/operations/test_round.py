# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.round`.

The module follows the template described in the package docstring.
"""

from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import util


class Kwargs(TypedDict, total=False):
    """Options for `ak.round`."""

    decimals: int
    out: Any
    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


DEFAULTS = Kwargs(
    decimals=0,
    out=ak._connect.numpy.UNSUPPORTED,
    highlevel=True,
    behavior=None,
    attrs=None,
)


class RelatedKwargs(TypedDict, total=False):
    """Options drawn together: `behavior` and `attrs` depend on `highlevel`."""

    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


def test_kwargs_match_signature() -> None:
    """Assert the option declarations agree with `ak.round`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.round,
        data_param_names={"array"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.round` on `array`.

    Every option is optional in the drawn dict, so the defaults are
    exercised as well; whether each option appears is drawn separately
    from its value. `behavior` and `attrs` affect only a high-level
    output, so they are drawn only when `highlevel` is not `False`.
    Only `None` and an empty `dict` are drawn for `behavior` (a
    mapping from names to classes) and `attrs`.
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
            {}, optional={"decimals": st.integers(min_value=-3, max_value=3)}
        )
    )

    return cast(Kwargs, {**related, **optional_independent})


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.round` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    # NumPy warns on values it cannot represent in the result (e.g., an
    # overflow), and pytest's `filterwarnings` setting turns warnings into
    # failures; these warnings come from the drawn values, not from a
    # failure of `ak.round`.
    with np.errstate(all="ignore"):
        ak.round(a, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. Of the options, only `decimals` decides; `out` is
    not drawn: `ak.round` does not support it.

    The rules, written against `ak.round`'s error paths:

    - A union with a categorical node under it (see
      `_union_over_categorical`): never `True`. Rebuilding the union
      merges its contents, and merging raises `NotImplementedError`
      ("merging categorical arrays is currently not implemented").
    - A string or a bytestring anywhere (see `_has_string`): never
      `True`. `ak.round` applies NumPy to the characters too and fails
      with `ValueError` ("ListOffsetArray is a string, so its
      'content' must be uint8 NumpyArray of char, ...") (#4739).
    - `datetime64` or `timedelta64` values (see `_has_temporal`): never
      `True`. NumPy's rounding raises `TypeError` on them.
    - Booleans with a `decimals` other than 0: never `True`. NumPy
      cannot cast the scaled result back to `bool`.
    - Any other form: always `True`.
    """
    if _union_over_categorical(form):
        return False
    if _has_string(form) or _has_temporal(form):
        return False
    if kwargs.get("decimals", DEFAULTS["decimals"]) != 0:
        return not any(
            node.is_numpy and node.primitive == "bool" for node in _forms(form)
        )
    return True


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    return False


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


def _has_temporal(form: ak.forms.Form) -> bool:
    """Return `True` if the form has `datetime64` or `timedelta64` values."""
    return any(
        node.is_numpy and node.primitive.startswith(("datetime64", "timedelta64"))
        for node in _forms(form)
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
