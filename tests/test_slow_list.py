"""
Checks the list of slow statistical checks in tests/conftest.py (the ones --skip-slow leaves out
locally and CI always runs) still names real tests.

Run it either way:
    python tests/test_slow_list.py
    pytest tests
"""
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from conftest import SLOW  # noqa: E402


def test_every_slow_check_named_in_conftest_exists():
    """A renamed test would drop out of the slow list without anyone noticing (it would then
    always run, which is safe, but --skip-slow would get slower). Every name must be a real test."""
    for filename, names in SLOW.items():
        with open(os.path.join(HERE, filename)) as source:
            tree = ast.parse(source.read())
        defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert names == {"*"} or names <= defined, f"{filename}: {sorted(names - defined)} not found"


if __name__ == "__main__":
    test_every_slow_check_named_in_conftest_exists()
    print("PASS  test_every_slow_check_named_in_conftest_exists")
