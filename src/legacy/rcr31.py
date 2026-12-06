"""Compatibility shim: legacy name for src/a1_correspondence.py (used by rcr33)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from a1_correspondence import *  # noqa
from a1_correspondence import run, load  # noqa
