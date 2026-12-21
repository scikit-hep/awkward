# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.top_k_indices`.

The module follows the template described in the package docstring.
"""

from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import known_issues, util


class Kwargs(TypedDict, total=False):
    """Options for `ak.top_k_indices`."""

    axis: int | None
    mode: str
    highlevel: bool
    behavior: dict[str, Any] | None
    attrs: dict[str, Any] | None


DEFAULTS = Kwargs(
    axis=-1,
    mode="largest",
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
    """Assert the option declarations agree with `ak.top_k_indices`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.top_k_indices,
        data_param_names={"array", "k"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.top_k_indices` on `array`.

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
                "mode": st.sampled_from(["largest", "smallest"]),
            },
        )
    )

    return cast(Kwargs, {**related, **optional_independent})


def st_k() -> st.SearchStrategy[int]:
    """Strategy for the argument `k` of `ak.top_k_indices`.

    A negative `k` is not drawn: `ak.top_k_indices` raises `ValueError`
    ("k must be a nonnegative integer").
    """
    return st.integers(min_value=0, max_value=4)


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.top_k_indices` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    k = data.draw(st_k(), label="k")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.top_k_indices(a, k, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. Of the options, only `axis` decides: `mode`
    never affects whether `ak.top_k_indices` raises.

    The rules, written against `ak.top_k_indices`'s deliberate error paths
    (`axis=None`, an ambiguous axis, axis beyond depth, records,
    strings, values that are not real numbers or booleans, merging
    categorical arrays):

    - A form `_selectable` rejects: never `True`, whatever the axis.
    - `axis=None`: never `True`. `ak.top_k_indices` raises `TypeError`
      ("'axis' must be an integer, not None").
    - Any other axis is first resolved against the depth (see
      `_normalize_axis`); an axis that stays negative is `False`.
    - A resolved `0`: always `True`.
    - A resolved positive axis: `True` when plain lists occupy every
      level of the form down to it (see `_all_lists_down_to`).
    """
    if not _selectable(form):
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
    if known_issues.has_issue_4727(a):
        return True
    return False


def _selectable(form: ak.forms.Form) -> bool:
    """Return `True` if `ak.top_k_indices` accepts the values of this form.

    The form must have no record, union, string, or categorical
    node, and every
    `NumpyArray` must hold booleans, integers, or real floats:
    `ak.top_k_indices` raises `TypeError` ("top_k requires real numeric or
    boolean values") on records, strings, and other dtypes. A union
    is left out: deciding which unions succeed is not modeled. A
    categorical node is left out too: to select at an outer axis,
    `ak.top_k_indices` pads ragged lists with missing values, and the padded
    categorical array can fail to merge (`NotImplementedError`,
    "merging categorical arrays is currently not implemented") or
    meet #4701.
    """
    stack = [form]
    while stack:
        node = stack.pop()
        if node.is_record or node.is_union:
            return False
        if node.parameter("__array__") in ("string", "bytestring", "categorical"):
            return False
        if node.is_numpy:
            if node.primitive not in _REAL_OR_BOOL:
                return False
        elif not node.is_unknown:
            stack.append(node.content)
    return True


_REAL_OR_BOOL = {
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "float128",
}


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
