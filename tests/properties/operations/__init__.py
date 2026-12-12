# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

"""Property tests for awkward operations, one module per operation.

The operation modules (`test_flatten.py`, `test_all.py`,
`test_any.py`, `test_ravel.py`, `test_sum.py`, `test_prod.py`,
`test_count.py`, `test_count_nonzero.py`, `test_argmin.py`,
`test_argmax.py`, `test_min.py`, `test_max.py`, `test_ptp.py`,
`test_mean.py`, `test_var.py`, `test_std.py`, `test_moment.py`,
`test_softmax.py`, `test_num.py`, `test_local_index.py`,
`test_is_none.py`, `test_firsts.py`, `test_singletons.py`,
`test_sort.py`, `test_argsort.py`, `test_drop_none.py`,
`test_pad_none.py`, `test_fill_none.py`, `test_combinations.py`,
`test_argcombinations.py`, `test_to_regular.py`,
`test_from_regular.py`, `test_run_lengths.py`, `test_top_k.py`,
`test_top_k_indices.py`, `test_top_k_values.py`,
`test_nan_to_none.py`, `test_nan_to_num.py`, `test_round.py`,
`test_real.py`, `test_imag.py`, `test_angle.py`, `test_full_like.py`,
`test_zeros_like.py`, `test_ones_like.py`, `test_fields.py`,
`test_parameters.py`, `test_type.py`, `test_backend.py`,
`test_is_valid.py`, `test_validity_error.py`,
`test_is_categorical.py`, `test_is_tuple.py`, `test_categories.py`)
follow one template, and each is a complete example to copy. The
identifiers are operation-invariant — only the module name and the
called operation say what is under test. `Kwargs`, `DEFAULTS`, and
`RelatedKwargs` declare the operation's options;
`test_kwargs_match_signature` checks them against the signature
(through `util`); `st_kwargs` draws an option dict in which every
option is optional, so the defaults are exercised too; and
`test_properties`, the single property test, draws an array and
options, keeps only the draws expected to succeed, and calls the
operation.

Two predicates decide which draws are kept. `_should_not_raise`
models the design — what the operation deliberately accepts and
refuses — and is re-derived for each operation.
`_would_raise_from_known_issue` skips draws that meet an open issue;
its clauses select predicates from `known_issues` and are deleted as
the issues are fixed. Both are conservative, and their safe
directions differ: a needlessly skipped draw costs only coverage
while a missing skip fails the suite, so narrow `_should_not_raise`
toward `False` and widen a `known_issues` trigger.

The `test_to_from_*` and `test_array_equal` modules are an earlier
family with their own pattern.
"""
