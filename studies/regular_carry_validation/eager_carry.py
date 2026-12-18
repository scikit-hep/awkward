# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE
"""Eager ``RegularArray._carry``, copied verbatim from
src/awkward/contents/regulararray.py at 3a9583fd55cc543438ff99204f8991ff8ea6d28c.

Not imported directly: tests/test_4485_regular_carry_validation.py reads this
file and ``compare.restore`` executes ``_carry`` into the real
``awkward.contents.regulararray`` namespace, so the test does not need
``git show`` of the base commit (CI checkouts are shallow).
"""

# ruff: noqa: F821  # Names are supplied by the AST-execution namespace.
# pylint: skip-file


class RegularArray:
    def _carry(self, carry: Index, allow_lazy: bool) -> Content:
        assert isinstance(carry, ak.index.Index)

        where = carry.data

        copied = allow_lazy == "copied"
        if not issubclass(where.dtype.type, np.int64):
            where = self._backend.nplike.astype(where, dtype=np.int64)
            copied = True

        negative = where < 0
        if self._backend.nplike.known_data:
            if self._backend.nplike.any(negative):
                if not copied:
                    where = where.copy()
                    copied = True
                where[negative] += self.length

            if self._backend.nplike.any(where >= self.length):
                raise ak._errors.index_error(self, where)

        if where.shape[0] is unknown_length or self._size is unknown_length:
            nextcarry = ak.index.Index64.empty(unknown_length, self._backend.nplike)
        else:
            nextcarry = ak.index.Index64.empty(
                where.shape[0] * self._size, self._backend.nplike
            )
        assert nextcarry.nplike is self._backend.nplike
        self._maybe_index_error(
            self._backend[
                "awkward_RegularArray_getitem_carry",
                nextcarry.dtype.type,
                where.dtype.type,
            ](
                nextcarry.data,
                where,
                where.shape[0],
                self._size,
            ),
            slicer=carry,
        )

        return RegularArray(
            self._content._carry(nextcarry, allow_lazy),
            self._size,
            where.shape[0],
            parameters=self._parameters,
        )
