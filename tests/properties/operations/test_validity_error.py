# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.validity_error`.

The module follows the template described in the package docstring.
"""

from typing import TypedDict, cast

import hypothesis_awkward.strategies as st_ak
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import known_issues, util


class Kwargs(TypedDict, total=False):
    """Options for `ak.validity_error`."""

    exception: bool


DEFAULTS = Kwargs(exception=False)


class RelatedKwargs(TypedDict, total=False):
    """Options drawn together; `ak.validity_error` has none."""


def test_kwargs_match_signature() -> None:
    """Assert the option declarations agree with `ak.validity_error`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.validity_error,
        data_param_names={"array"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


@st.composite
def st_kwargs(draw: st.DrawFn, array: ak.Array) -> Kwargs:
    """Strategy for options of `ak.validity_error` on `array`.

    Every option is optional in the drawn dict, so the defaults are
    exercised as well; whether each option appears is drawn separately
    from its value.
    """
    optional_independent = draw(
        st.fixed_dictionaries({}, optional={"exception": st.booleans()})
    )

    return cast(Kwargs, {**optional_independent})


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.validity_error` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.validity_error(a, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`. Only `exception` decides.

    The rules, written against `ak.validity_error`'s error paths:

    - `exception=True`: never `True`. `ak.validity_error` then raises
      `ValueError` on an invalid array, and the drawn arrays include
      invalid ones (e.g., a union of mergeable contents); deciding
      validity is what the operation does, so it is left out here.
    - `exception=False`: always `True`.
    """
    return not kwargs.get("exception", DEFAULTS["exception"])


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    if known_issues.has_issue_4509(a):
        return True
    return False
