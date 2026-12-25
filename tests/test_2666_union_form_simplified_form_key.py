# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import awkward as ak


def test_form_keys_are_preserved():
    contents = [
        ak.forms.NumpyForm("int64", form_key="numbers"),
        ak.forms.ListOffsetForm(
            "i64",
            ak.forms.NumpyForm("int64", form_key="items"),
            form_key="lists",
        ),
    ]
    form = ak.forms.UnionForm.simplified("i8", "i64", contents, form_key="union")

    assert form.form_key == "union"
    assert form.contents[0].form_key == "numbers"
    assert form.contents[1].form_key == "lists"
    assert form.contents[1].content.form_key == "items"


def test_union_form_key_is_preserved_after_merging():
    contents = [
        ak.forms.NumpyForm("int64"),
        ak.forms.NumpyForm("float64"),
        ak.forms.ListOffsetForm("i64", ak.forms.NumpyForm("int64")),
    ]
    form = ak.forms.UnionForm.simplified("i8", "i64", contents, form_key="union")

    assert form.form_key == "union"
    assert len(form.contents) == 2


def test_form_keys_are_preserved_next_to_merged_contents():
    contents = [
        ak.forms.NumpyForm("int64", form_key="ints"),
        ak.forms.NumpyForm("float64", form_key="floats"),
        ak.forms.ListOffsetForm(
            "i64",
            ak.forms.NumpyForm("int64", form_key="items"),
            form_key="lists",
        ),
    ]
    form = ak.forms.UnionForm.simplified("i8", "i64", contents, form_key="union")

    assert form.contents[0].form_key is None
    assert form.contents[1].form_key == "lists"
    assert form.contents[1].content.form_key == "items"


def test_form_keys_are_preserved_when_wrapped_in_option():
    contents = [
        ak.forms.NumpyForm("int64", form_key="numbers"),
        ak.forms.IndexedOptionForm(
            "i64",
            ak.forms.RecordForm([ak.forms.NumpyForm("int64")], ["x"]),
            form_key="option",
        ),
    ]
    form = ak.forms.UnionForm.simplified("i8", "i64", contents, form_key="union")

    assert form.contents[0].content.form_key == "numbers"
    assert form.contents[1].form_key == "option"
