# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import subprocess
import sys
import textwrap

import pytest
from hypothesis import given
from hypothesis import strategies as st

import awkward as ak


@pytest.mark.parametrize("value", [None, True, 42, 1.5, 1.5 + 2j, b"value", "value"])
def test_nested_terminal_scalars(value):
    assert ak.from_iter([[value], [], [value]]).to_list() == [[value], [], [value]]


@pytest.mark.skipif(sys.platform.startswith("emscripten"), reason="no subprocess")
@pytest.mark.parametrize("value", [None, True, 42, 1.5, 1.5 + 2j, b"value", "value"])
@pytest.mark.parametrize("as_list,limit", [(False, 50), (True, 102)])
def test_terminal_scalars_obey_a_changed_depth_limit(value, as_list, limit):
    code = textwrap.dedent(
        f"""
        import sys
        import awkward as ak
        from awkward_cpp.lib import _ext

        class LowerLimit:
            def tolist(self):
                sys.setrecursionlimit({limit})
                return {([value] if as_list else value)!r}

        original_limit = sys.getrecursionlimit()
        nested = LowerLimit()
        for _ in range(100):
            nested = [nested]
        try:
            _ext.ArrayBuilder(initial=1024, resize=8).fromiter(nested)
        except RecursionError as error:
            assert "maximum recursion depth exceeded in ak.from_iter" in str(error)
        else:
            raise AssertionError("terminal scalar bypassed the current depth limit")
        finally:
            sys.setrecursionlimit(original_limit)

        # Every recursive frame must unwind its counter after the error.
        assert ak.from_iter([[1.0, 2.0]]).to_list() == [[1.0, 2.0]]
        """
    )
    process = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert process.returncode == 0, process.stderr


def test_list_subclasses_and_conversion_hooks_keep_iteration_behavior():
    class DifferentIteration(list):
        def __iter__(self):
            yield 10.0
            yield 20.0

    assert ak.from_iter(DifferentIteration([1.0, 2.0])).to_list() == [10.0, 20.0]
    values = [1.0]

    class AppendDuringConversion:
        def tolist(self):
            values.append(3.0)
            return 2.0

    values.append(AppendDuringConversion())
    assert ak.from_iter(values).to_list() == [1.0, 2.0, 3.0]


@given(
    st.lists(
        st.lists(
            st.one_of(
                st.none(),
                st.booleans(),
                st.integers(min_value=-(2**31), max_value=2**31 - 1),
                st.floats(allow_nan=False, allow_infinity=False, width=32),
                st.complex_numbers(allow_nan=False, allow_infinity=False, width=64),
                st.binary(max_size=8),
                st.text(alphabet=st.characters(exclude_categories=("Cs",)), max_size=8),
            ),
            max_size=8,
        ),
        max_size=6,
    )
)
def test_exact_scalar_lists_match_the_generic_iterator_path(values):
    class IterableList(list):
        pass

    generic = IterableList(IterableList(row) for row in values)
    actual = ak.from_iter(values)
    expected = ak.from_iter(generic)
    assert actual.layout.form == expected.layout.form
    assert ak.almost_equal(actual, expected)
