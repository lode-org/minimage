"""filter_shifted warns beside a linkcell that counts shifts the other way.

The warning comes once per process, so each case runs in its own.
"""

import subprocess
import sys
from pathlib import Path

import pytest

# `python -c` puts its working directory first on the path. From the checkout it
# would import the source folder `minimage`, which has no built module.
HERE = Path(__file__).parent

SCRIPT = """
import sys, types, warnings
import minimage

def call(edge):
    cell = minimage.Cell.ortho(edge, 10.0, 10.0)
    out = minimage.filter_shifted(cell, [[-0.5, 5.0, 5.0], [-9.5, 5.0, 5.0]], [0], [1], [[-1, 0, 0]], 4.0)
    return len(out["i"])

def beside(version):
    sys.modules["linkcell"] = types.SimpleNamespace(**({} if version is None else {"__version__": version}))

with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
"""


def run(body):
    lines = "".join(f"    {line}\n" for line in body.splitlines())
    done = subprocess.run([sys.executable, "-c", SCRIPT + lines], cwd=HERE, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("version", ["0.9.0", "0.9.1", "0.8.10", "0.9.0rc1"])
def test_an_older_linkcell_warns_once_for_a_negative_edge(version):
    run(
        f"""beside({version!r})
call(10.0)
assert not seen
assert call(-10.0) == 1
assert call(-10.0) == 1
assert [w.category for w in seen] == [RuntimeWarning]
assert "linkcell {version} " in str(seen[0].message) and "0.10.0" in str(seen[0].message)
assert seen[0].filename == "<string>\""""
    )


@pytest.mark.parametrize("version", ["0.10.0", "0.10.0rc1", "0.11.2", "1.0.0", "unknown", 9, None])
def test_no_other_linkcell_warns(version):
    run(f"beside({version!r})\ncall(-10.0)\nassert not seen")


def test_a_linkcell_that_is_not_imported_stays_so():
    run("call(-10.0)\nassert not seen and 'linkcell' not in sys.modules")


def test_a_linkcell_imported_later_still_warns():
    run("call(-10.0)\nbeside('0.9.0')\ncall(-10.0)\nassert len(seen) == 1")


def test_a_sheared_cell_does_not_warn():
    run(
        """beside("0.9.0")
cell = minimage.Cell.from_ase([[-10.0, 0.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
minimage.filter_shifted(cell, [[0.0, 0.0, 0.0]], [], [], [], 1.0)
assert not seen"""
    )


def test_the_warning_as_an_error_is_raised_each_time():
    run(
        """beside("0.9.0")
warnings.simplefilter("error")
for _ in range(2):
    try:
        call(-10.0)
    except RuntimeWarning:
        continue
    raise SystemExit("no warning")"""
    )
