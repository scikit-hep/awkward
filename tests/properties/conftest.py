import os

import pytest

collect_ignore_glob = []


# Hypothesis adds its statistics to junit.xml only without pytest-xdist.
# user_properties reach junit.xml from xdist workers too.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    stats = getattr(item, "hypothesis_statistics", None)
    if stats is not None and report.when == "teardown":
        report.user_properties.append(("hypothesis-statistics", stats))


try:
    import hypothesis_awkward  # noqa: F401
except ModuleNotFoundError:
    collect_ignore_glob.append("**/test_*.py")
else:
    from hypothesis import settings

    # Settings not given here fall back to the profile active at registration
    # time. On GitHub Actions, hypothesis auto-loads its built-in "ci" profile
    # (derandomize=True, deadline=None, database=None, print_blob=True).
    settings.register_profile("default", max_examples=200)
    settings.register_profile(
        "nightly",
        max_examples=10_000,
        deadline=None,
        print_blob=True,
        # The inherited "ci" value (True) would test the same examples nightly.
        derandomize=False,
    )
    # GPU validation includes first-use JIT builds and shared-GPU contention.
    # Match CI's no-deadline behavior without changing normal local defaults
    # or reducing the default profile's example count.
    settings.register_profile(
        "cuda-validation",
        parent=settings.get_profile("default"),
        deadline=None,
        derandomize=True,
        database=None,
        print_blob=True,
    )
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
