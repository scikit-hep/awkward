# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

import numpy as np
import pytest

import awkward as ak


@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("op", [ak.sort, ak.argsort])
def test_sort_listoffsetarray_with_nonzero_offsets_origin(op, ascending):
    content = np.arange(20)[::-1].copy()
    layout = ak.contents.ListOffsetArray(
        ak.index.Index64(np.array([5, 7, 10])), ak.contents.NumpyArray(content)
    )
    expected = op(ak.Array(layout.to_list()), ascending=ascending)
    assert op(layout, ascending=ascending).to_list() == expected.to_list()
