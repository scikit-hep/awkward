# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for `ak.is_categorical`.

The module follows the template described in the package docstring.
"""

from typing import TypedDict

import hypothesis_awkward.strategies as st_ak
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

import awkward as ak
from tests.properties.operations import util


class Kwargs(TypedDict, total=False):
    """Options for `ak.is_categorical`."""


DEFAULTS = Kwargs()


class RelatedKwargs(TypedDict, total=False):
    """Options drawn together; `ak.is_categorical` has none."""


def test_kwargs_match_signature() -> None:
    """Assert the option declarations agree with `ak.is_categorical`'s parameters."""
    util.assert_kwargs_match_signature(
        func=ak.is_categorical,
        data_param_names={"array"},
        kwargs_cls=Kwargs,
        defaults=DEFAULTS,
        related_cls=RelatedKwargs,
    )


def st_kwargs(array: ak.Array) -> st.SearchStrategy[Kwargs]:
    """Strategy for options of `ak.is_categorical` on `array`.

    `ak.is_categorical` takes no options, so the drawn dict is always empty; the
    strategy keeps the template's shape.
    """
    return st.just(Kwargs())


@settings(suppress_health_check=[HealthCheck.filter_too_much])
@given(data=st.data())
def test_properties(data: st.DataObject) -> None:
    """Assert `ak.is_categorical` does not raise on a draw expected to succeed."""
    a = data.draw(st_ak.constructors.arrays(), label="a")
    kwargs = data.draw(st_kwargs(a), label="kwargs")

    assume(_should_not_raise(a.layout.form, kwargs))

    assume(not _would_raise_from_known_issue(a, kwargs))

    ak.is_categorical(a, **kwargs)

    # TODO: assert properties


def _should_not_raise(form: ak.forms.Form, kwargs: Kwargs) -> bool:
    """Return `True` if the operation should be successful.

    Conservative: `False` makes no statement — the call may still
    succeed; a rule shown too permissive by a failure is narrowed
    toward `False`.

    `ak.is_categorical` has no deliberate error path for an array: every
    form is accepted.
    """
    return True


def _would_raise_from_known_issue(a: ak.Array, kwargs: Kwargs) -> bool:
    """Return `True` if an open issue affects the operation.

    One clause per issue; the predicates and their descriptions are
    in `known_issues`, and this function applies any option
    conditions.
    """
    return False
