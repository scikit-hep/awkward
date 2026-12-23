# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE


from contextlib import nullcontext

import pytest

import awkward as ak


@pytest.fixture(params=["cpu", "cuda"])
def left(request):
    if request.param == "cuda":
        pytest.importorskip("cupy")
    return ak.Array([1, 2, 3], backend=request.param)


def check_compatibility(left):
    if ak.backend(left) == "cuda":
        return pytest.raises(
            ValueError, match="cannot operate on arrays with incompatible backends"
        )
    return nullcontext()


right = ak.Array([100, 200, 300.0], backend="cpu")
typetracer = ak.Array([44, 55, 66], backend="typetracer")


def test_concatenate(left):
    with check_compatibility(left):
        ak.concatenate((left, right))

    result = ak.concatenate((left, typetracer))
    assert ak.backend(result) == "typetracer"


def test_broadcast_arrays(left):
    with check_compatibility(left):
        ak.broadcast_arrays(left, right)

    result = ak.broadcast_arrays(left, typetracer)
    assert all(ak.backend(x) == "typetracer" for x in result)


def test_broadcast_fields(left):
    with check_compatibility(left):
        ak.broadcast_fields(left, right)

    result = ak.broadcast_fields(left, typetracer)
    assert all(ak.backend(x) == "typetracer" for x in result)


def test_cartesian(left):
    with check_compatibility(left):
        ak.cartesian((left, right), axis=0)

    result = ak.cartesian((left, typetracer), axis=0)
    assert ak.backend(result) == "typetracer"


def test_to_rdataframe():
    pytest.importorskip("ROOT")
    array = ak.Array([100, 200, 300.0], backend="typetracer")
    with pytest.raises(
        TypeError,
        match="from an nplike without known data to an nplike with known data",
    ):
        ak.to_rdataframe({"array": array})


def test_transform(left):
    def apply(layouts, backend, **kwargs):
        if not all(x.is_numpy for x in layouts):
            return
        return tuple(x.copy(data=backend.nplike.asarray(x.data) * 2) for x in layouts)

    with check_compatibility(left):
        ak.transform(apply, left, right)

    result = ak.transform(apply, left, typetracer)
    assert all(ak.backend(x) == "typetracer" for x in result)
