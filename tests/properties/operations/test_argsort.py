# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.argsort`.

The module follows the template described in the package docstring.
"""

from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import known_issues, util


class Kwargs(TypedDict, total=False):
    """Options for `ak.argsort`."""

    axis: int | None
    ascending: bool
    stable: bool
    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


DEFAULTS = Kwargs(
    axis=-1,
    ascending=True,
    stable=True,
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
    """Assert the option declarations agree with `ak.argsort`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.argsort,
        data_param_names={"array"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.argsort` on `array`.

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
        st.fixed_dictionaries(
            {},
            optional={
                "axis": _st_axes(),
                "ascending": st.booleans(),
                "stable": st.booleans(),
            },
        )
    )

    return cast(Kwargs, {**related, **optional_independent})


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.argsort` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.argsort(a, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. Of the options, only `axis` decides: the others
    never affect whether `ak.argsort` raises.

    The rules, written against `ak.argsort`'s deliberate error paths
    (`axis=None`, axis beyond depth, records, irreducible unions,
    complex numbers):

    - A form `_sortable` rejects: never `True`, whatever the axis.
    - `axis=None`: never `True`. `ak.argsort` raises `TypeError`
      ("'axis' must be an integer, not None").
    - Any other axis is first resolved against the depth (see
      `_normalize_axis`); an axis that stays negative is `False`.
    - A resolved `0`: always `True`.
    - A resolved positive axis: `True` when plain lists occupy every
      level of the form down to it (see `_all_lists_down_to`). The
      descent stops at a string, although `ak.argsort` also orders
      strings.
    """
    if not _sortable(form):
        return False
    axis = kwargs.get("axis", DEFAULTS["axis"])
    if axis is None:
        return False
    axis = _normalize_axis(axis, form)
    if axis < 0:
        return False
    if axis == 0:
        return True
    return _all_lists_down_to(axis, form)


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    if known_issues.has_issue_4701(a):
        return True
    return False


def _normalize_axis(axis: int, form: ak.forms.Form) -> int:
    """Resolve a negative `axis` against the form's depth.

    A non-negative `axis` is already resolved and passes through. A
    resolved axis is non-negative, so a negative result indicates that
    none exists: a negative axis is ambiguous on a branching form
    (the axis is returned unchanged), and an axis below `-depth` is
    beyond the form (the resolution stays negative).
    """
    if axis >= 0:
        return axis
    branches, depth = form.branch_depth
    if branches:
        return axis
    return axis + depth


def _all_lists_down_to(axis: int, form: ak.forms.Form) -> bool:
    """Return `True` if plain lists occupy every level down to `axis`.

    Descends only through option, indexed, and list nodes (regular
    lists included), none of which may carry an `__array__` parameter
    (that parameter overrides structural semantics: a string is a
    list of characters only structurally); a record, union, or leaf
    ends the descent. `axis` must be positive.
    """
    node = form
    levels = 0
    while levels < axis:
        if node.parameter("__array__") is not None:
            return False
        if node.is_option or node.is_indexed:
            node = node.content
        elif node.is_list:
            node = node.content
            levels += 1
        else:
            return False
    return True


def _sortable(form: ak.forms.Form) -> bool:
    """Return `True` if `ak.argsort` runs on this form at every axis it has.

    A union raises `ValueError` ("cannot argsort an irreducible
    UnionArray") in some configurations, and deciding them is left
    out; a record makes `ak.argsort` raise `NotImplementedError`. Both
    are refused, so the accepted forms are single chains of list,
    option, and indexed nodes down to a leaf. A complex leaf makes
    `ak.argsort` raise `TypeError` ("sorting complex numbers is not
    supported").
    """
    node = form
    while True:
        if node.is_record or node.is_union:
            return False
        if node.is_numpy:
            return not node.primitive.startswith("complex")
        if node.is_unknown:
            return True
        node = node.content
