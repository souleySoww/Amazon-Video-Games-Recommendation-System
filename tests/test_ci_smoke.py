"""Smoke test so CI has something to run from day one.

Real conformity tests are added per PR as modules land in src/ (metrics,
baselines, ...). This one just proves the pipeline (install -> lint -> test) works.
"""

import sys


def test_python_is_recent():
    assert sys.version_info >= (3, 10)
