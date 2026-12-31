# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("cupy")
pytest.importorskip("cuda.compute")

spec = importlib.util.spec_from_file_location(
    "string_sort_contract", Path(__file__).with_name("test_4478_cccl_string_sorting.py")
)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("empty_groups", [True, False])
@pytest.mark.parametrize(
    "words,parents",
    [
        ([b"a", b"a\x00", b"a\x00\x00", b"", b"\x00"], [0] * 5),
        (
            [b"abcdefgh", b"abcdefgh\x00", b"abcdefghb", b"abcdefgha", b"abcdefgh"],
            [0] * 5,
        ),
    ],
)
def test_prefix_argsort(ascending, stable, local, empty_groups, words, parents):
    contract.test_string_argsort(ascending, stable, local, empty_groups, words, parents)


@pytest.mark.parametrize("ascending", [True, False])
@pytest.mark.parametrize("stable", [True, False])
@pytest.mark.parametrize(
    "words",
    [
        [b"a", b"a\x00", b"a\x00\x00", b"", b"\x00"],
        [b"abcdefgh", b"abcdefgh\x00", b"abcdefghb", b"abcdefgha", b"abcdefgh"],
        [b"z" * 10000, b"", b"a", b"", b"b" * 300, b""],
    ],
)
def test_prefix_and_byte_gather(ascending, stable, words):
    contract.test_packed_string_sort(ascending, stable, words)
