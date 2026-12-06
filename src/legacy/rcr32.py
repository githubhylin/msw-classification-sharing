"""Compatibility shim: legacy name for src/a2_retention.py (used by rcr33)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from a2_retention import *  # noqa
from a2_retention import run, load  # noqa
