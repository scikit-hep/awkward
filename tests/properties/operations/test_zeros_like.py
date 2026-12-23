# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.zeros_like`.

The module follows the template described in the package docstring.
"""

from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import known_issues, util


class Kwargs(TypedDict, total=False):
    """Options for `ak.zeros_like`."""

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
    """Assert the option declarations agree with `ak.zeros_like`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.zeros_like,
        data_param_names={"array"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.zeros_like` on `array`.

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


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.zeros_like` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.zeros_like(a, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. Of the options, only `dtype` decides.

    The rules, written against `ak.zeros_like`'s error paths:

    - A union with a categorical node under it (see
      `_union_over_categorical`): never `True`. Rebuilding the union
      merges its contents, and merging raises `NotImplementedError`
      ("merging categorical arrays is currently not implemented").
    - A string or a bytestring with a `datetime64` or `timedelta64`
      `dtype`: never `True`. `ak.zeros_like` converts empty strings
      to the `dtype`, and NumPy raises `ValueError` ("Could not
      convert object to NumPy timedelta").
    - Any other form and `dtype`: always `True`.
    """
    if _union_over_categorical(form):
        return False
    dtype = kwargs.get("dtype", DEFAULTS["dtype"])
    if dtype is not None and dtype.kind in "mM":
        return not _has_string(form)
    return True


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    if kwargs.get("dtype", DEFAULTS["dtype"]) is not None:
        if known_issues.has_issue_4738(a):
            return True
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
