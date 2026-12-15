"""Turn "the Neuron toolchain is not installed" into a SKIP instead of a FAILURE.

``pytest tests/nki`` under ``.conda/nomad`` reported **22 failed**; under ``.conda/nomad-nki`` the
same tests report **65 passed, 4 skipped**. Every one of the 22 was the same
``ModuleNotFoundError: No module named 'nki'`` -- the default environment has no Neuron toolchain,
which is why these tests carry ``pytestmark = pytest.mark.nki`` and why CI deselects them with
``-m "not nki"``. Nothing was broken. But the suite said 22 things were, and a reader in the default
environment -- including the author of this file, for several minutes -- concludes the Trainium
backend is broken. **A test that fails on an absent optional dependency is indistinguishable from a
test that fails on a broken feature**, and only one of those is worth anyone's attention.

Three approaches were considered, and the narrow one is here for a reason:

1. *Module-level ``importorskip``.* Over-skips: **44 of these tests pass without the toolchain**.
   They lower PKIR to NKI source and assert on the generated Python, which needs no Neuron
   anything. Skipping them in the default environment would discard the only signal that environment
   can give, to fix a presentation problem.
2. *Skip everything marked ``nki`` when the import fails.* Same over-skip, same cost.
3. *This:* convert the specific failure into a skip, and nothing else. The 44 keep passing, the 22
   become skips that say what to run instead, and a genuine breakage in the NKI lowering code still
   fails loudly, because it is not an ``ImportError`` for ``nki``.

``test_nki_norm.py`` is why this is a hook and not a decorator: it never imports ``nki`` itself. It
calls ``kernel.simulate(...)``, and the import happens several frames down inside
``nomad.lowering.nki``. There is no import statement in those tests to wrap, so the only place that
sees the failure is the call.

``test_nki_device.py`` already gets this right by hand -- it probes for the runtime and skips with a
message naming the ``nrtpy`` wheel and ``libnrt.so.1``. Its 4 skips are the on-device *execution*
tests and are NOT affected here: they raise no exception, so this wrapper never sees them.
"""

from __future__ import annotations

import pytest

#: The import this file exists to reclassify. Matched exactly against ``ImportError.name`` and, for
#: submodules, against the leading dotted segment -- ``nki.language`` and ``nki.runtime`` are the
#: same absent toolchain as ``nki``. Deliberately NOT a substring test over the message: a message
#: search would also catch a genuine bug whose text happens to mention the word, and reclassifying a
#: real failure as a skip is the one outcome worse than the problem being fixed here.
_TOOLCHAIN = "nki"


def _is_missing_toolchain(exc: BaseException) -> bool:
    """True if ``exc``, or anything that caused it, is the absent-``nki`` import.

    The cause chain is walked rather than the top exception alone because ``nomad`` deliberately
    does not let the raw ``ImportError`` escape: ``lowering/nki/kernel.py:203`` catches it and
    re-raises ``LoweringError("L-TOOLCHAIN", ...)``, which is the RIGHT behaviour for a compiler --
    "your toolchain is missing" is a lowering diagnostic, not a stray Python error. Six of these
    tests fail that way and the first version of this hook, which caught ``ImportError`` only, left
    all six failing. Walking ``__cause__``/``__context__`` handles the wrapper without this file
    having to know ``LoweringError`` exists or which code it uses.

    The walk is bounded and tracks what it has seen: ``__context__`` chains can be cyclic when an
    exception is raised while handling itself, and an unbounded walk would hang the test run.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen and len(seen) < 32:
        seen.add(id(cur))
        name = getattr(cur, "name", None)
        if isinstance(cur, ImportError) and name:
            if name == _TOOLCHAIN or name.startswith(f"{_TOOLCHAIN}."):
                return True
        cur = cur.__cause__ or cur.__context__
    return False


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):  # noqa: ANN201
    """Reclassify a missing-``nki`` failure as a skip, for ``nki``-marked tests only.

    Scoped to the marker as well as to the cause chain so that this cannot quietly change the
    verdict of a test elsewhere in the suite that imports ``nki`` on purpose and means the failure.
    """
    try:
        return (yield)
    except Exception as exc:
        if item.get_closest_marker("nki") is not None and _is_missing_toolchain(exc):
            pytest.skip(
                "the Neuron toolchain is not installed in this interpreter "
                "(No module named 'nki'). These tests need it: run them with "
                "`.conda/nomad-nki/bin/python -m pytest tests/nki`, which reports "
                "65 passed / 4 skipped on a Trainium node. CI deselects them with -m 'not nki'."
            )
        raise
