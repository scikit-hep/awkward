# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.fill_none`.

The module follows the template described in the package docstring.
"""

from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import known_issues, util


class Kwargs(TypedDict, total=False):
    """Options for `ak.fill_none`."""

    axis: int | None
    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


DEFAULTS = Kwargs(axis=-1, highlevel=True, behavior=None, attrs=None)


class RelatedKwargs(TypedDict, total=False):
    """Options drawn together: `behavior` and `attrs` depend on `highlevel`."""

    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


def test_kwargs_match_signature() -> None:
    """Assert the option declarations agree with `ak.fill_none`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.fill_none,
        data_param_names={"array", "value"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.fill_none` on `array`.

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

    def _st_axes() -> st.SearchStrategy[int | None]:
        """Strategy for the option `axis` on `array`.

        Draws `None` or an integer in `[-depth, depth)` for the
        array's maximum depth; an axis that does not exist for the
        drawn form is left to `_should_not_raise`.
        """
        depth = array.layout.minmax_depth[1]
        return st_ak.misc.none_or(st.integers(min_value=-depth, max_value=depth - 1))

    related = draw(_st_related_kwargs())

    optional_independent = draw(
        st.fixed_dictionaries({}, optional={"axis": _st_axes()})
    )

    return cast(Kwargs, {**related, **optional_independent})


def st_value() -> st.SearchStrategy[Any]:
    """Strategy for the argument `value` of `ak.fill_none`.

    Draws a scalar: a boolean, an integer, a float, or a string.
    `None` is not drawn: `ak.fill_none` raises `TypeError` on it
    ("Encountered a None value, but None conversion/promotion is
    disabled").
    """
    # TODO: draw arrays and records as `value`; an array must
    # broadcast against the array to fill.
    return st.one_of(
        st.booleans(),
        st.integers(min_value=-(2**63), max_value=2**63 - 1),
        st.floats(),
        st.text(max_size=3),
    )


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.fill_none` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    value = data.draw(st_value(), label="value")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.fill_none(a, value, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. No option affects whether `ak.fill_none` raises:
    `axis=None` fills every level, and an integer axis that has no
    option node leaves the array unchanged.

    The rules, written against `ak.fill_none`'s deliberate error
    paths (a `None` value, which `st_value` does not draw, and merging
    categorical arrays):

    - A union with a categorical node under it: never `True`.
      `ak.fill_none` merges the union's contents and raises
      `NotImplementedError` ("merging categorical arrays is currently
      not implemented").
    - Any other form: always `True`.
    """
    return not any(
        node.is_union
        and any(
            sub.parameter("__array__") == "categorical"
            for content in node.contents
            for sub in _forms(content)
        )
        for node in _forms(form)
    )


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    if known_issues.has_issue_4723(a):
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
