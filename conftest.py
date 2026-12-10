"""Pytest bootstrap: make the repository root importable when tests live in
``tests/`` and pytest is launched from the repository root or elsewhere.
The library itself has no test-time dependencies (Python standard library).
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
