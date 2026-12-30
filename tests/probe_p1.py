import awkward as ak
from awkward._layout import HighLevelContext

with HighLevelContext() as ctx:
    print(repr(ctx.unwrap("z", allow_record=False, primitive_policy="pass-through")))
    print(repr(ctx.unwrap(b"z", allow_record=False, primitive_policy="pass-through")))

c = ak.Array([True, False])
for x, y in [
    (ak.Array(["ab", "c"]), "z"),
    ("z", ak.Array(["ab", "c"])),
    ("z", "w"),
    (ak.Array([b"ab", b"c"]), b"z"),
    (ak.Array([["ab", "c"], ["d"]]), "z"),
    (ak.Array([1, 2]), "z"),
]:
    cc = (
        c
        if not (isinstance(x, ak.Array) and x.ndim == 2)
        else ak.Array([[True, False], [False]])
    )
    try:
        r = ak.where(cc, x, y)
        print(r.type, r.tolist())
    except Exception as e:
        print("ERR", type(e).__name__, e)
