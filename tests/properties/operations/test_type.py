# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.type`.

The module follows the template described in the package docstring.
"""

from typing import Any, TypedDict, cast

import hypothesis_awkward.strategies as st_ak
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import util


class Kwargs(TypedDict, total=False):
    """Options for `ak.type`."""

    behavior: dict[str, Any] | None


DEFAULTS = Kwargs(behavior=None)


class RelatedKwargs(TypedDict, total=False):
    """Options drawn together; `ak.type` has none."""


def test_kwargs_match_signature() -> None:
    """Assert the option declarations agree with `ak.type`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.type,
        data_param_names={"array"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.type` on `array`.

    Every option is optional in the drawn dict, so the defaults are
    exercised as well; whether each option appears is drawn separately
    from its value. `ak.type` has no `highlevel`, so `behavior` is
    drawn independently. Only `None` and an empty `dict` are drawn for
    `behavior` (a mapping from names to classes).
    """
    optional_independent = draw(
        st.fixed_dictionaries(
            {},
            optional={
                # TODO: generate non-empty `behavior`. An entry is
                # inert unless its key matches a lookup for the drawn
                # array; a matching entry could change what raises,
                # so `_should_not_raise` would then have to model the
                # drawn entries.
                "behavior": st_ak.misc.none_or(st.builds(dict)),
            },
        )
    )

    return cast(Kwargs, {**optional_independent})


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.type` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.type(a, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`.

    `ak.type` has no deliberate error path for an array: every form
    is accepted.
    """
    return True


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    return False
