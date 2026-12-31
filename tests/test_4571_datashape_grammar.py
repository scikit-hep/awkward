# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from pathlib import Path

import pytest

import awkward as ak

GRAMMAR = Path(ak.types.__file__).parent / "_awkward_datashape_grammar.g"
assert GRAMMAR.is_file()


def test_returns_the_grammar_file():
    assert ak.types.datashape_grammar() == GRAMMAR.read_text(encoding="utf-8")


def test_lark_reads_the_grammar():
    lark = pytest.importorskip("lark")
    parser = lark.Lark(ak.types.datashape_grammar(), parser="lalr")
    tree = parser.parse("var * int64")
    assert tree.data == "start"
